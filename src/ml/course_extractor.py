"""
course_extractor.py - Layout-aware extraction of student-course grades and
summary (credits / SGPA / CGPA) rows from MSRIT result sheets.

Why a positional model
----------------------
The result sheets come in at least five layouts: the course-code row can sit
above or on the 'Sl No.' row, GR/GP columns sit at different offsets on
different pages, names may spill into the first grade column, and two files
are PDFs. Instead of fixed column indices, both Excel and PDF sheets are
converted to the same structure - rows of (x, text) tokens - and every page is
interpreted from its own header:

  * the GR/GP label row defines the grade columns of that page;
  * course codes, titles and L:T:P:S credit patterns found in the header rows
    above it are attached to the nearest grade column;
  * each student row's tokens are attached to the nearest GR/GP column
    (exact column for Excel, a small x-tolerance for PDF).

For Excel, x is the column index; for PDF, x is the text-origin x coordinate
obtained from pypdf's text visitor.

Nothing here decides pass/fail or drops data. Anything that cannot be mapped
is reported as an anomaly with its source reference.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.ml.course_codes import is_code_like, is_ltps, parse_ltps
from src.ml.grades import looks_like_grade, normalize_grade
from src.ml.usn import is_usn

LABEL_TOKENS = {"SL NO.", "SL.NO.", "SL NO", "SL.NO", "USN", "NAME"}
META_MARKERS = ("SEMESTER", "NO OF PAGES", "RAMAIAH", "AUTONOMOUS", "EXAMINATION",
                "PROVISIONAL", "ACADEMIC YEAR", "SIGNATURE", "CONTROLLER", "PRINCIPAL")

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8}

SUMMARY_FIELDS = ["credits_acquired", "credits_registered", "sgpa", "tgp_prev", "tcre_prev",
                  "cuml_points", "cuml_credits", "cgpa", "cuml_reg_credits"]


@dataclass
class Token:
    x: float
    text: str


@dataclass
class Row:
    tokens: List[Token]
    ref: str          # traceable location: "r123" (Excel row) or "p2:y602.2" (PDF)
    page: int

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens)


@dataclass
class CourseColumn:
    gr_x: float
    gp_x: Optional[float]
    code: Optional[str] = None
    ltps: Optional[str] = None
    title_parts: List[str] = field(default_factory=list)

    @property
    def center(self) -> float:
        return self.gr_x if self.gp_x is None else (self.gr_x + self.gp_x) / 2.0

    @property
    def title(self) -> Optional[str]:
        t = " ".join(p.replace("\n", " ") for p in self.title_parts).strip()
        return re.sub(r"\s+", " ", t) or None


@dataclass
class ExtractionResult:
    source_path: str
    mode: str
    meta: Dict[str, Any]
    course_rows: List[Dict[str, Any]]
    summary_rows: List[Dict[str, Any]]
    anomalies: List[Dict[str, Any]]
    pages_with_courses: int
    pages_with_summary: int


# --------------------------------------------------------------------------- readers

def _cell_text(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    s = str(v).strip()
    return s or None


def read_excel_rows(path: str) -> List[Row]:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows: List[Row] = []
    try:
        for s_idx, ws in enumerate(wb.worksheets):
            for r_idx, values in enumerate(ws.iter_rows(values_only=True), start=1):
                toks = [Token(float(c), t) for c, v in enumerate(values)
                        if (t := _cell_text(v)) is not None]
                if toks:
                    ref = f"r{r_idx}" if len(wb.worksheets) == 1 else f"{ws.title}!r{r_idx}"
                    rows.append(Row(toks, ref, s_idx))
    finally:
        wb.close()
    return rows


def read_pdf_rows(path: str, y_tol: float = 2.5) -> List[Row]:
    from pypdf import PdfReader
    reader = PdfReader(path)
    rows: List[Row] = []
    for p_idx, page in enumerate(reader.pages, start=1):
        frags: List[Tuple[float, float, str]] = []

        def visit(text, cm, tm, font_dict, font_size):
            t = text.strip() if text else ""
            if not t:
                return
            x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
            y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
            frags.append((y, x, t))

        page.extract_text(visitor_text=visit)
        frags.sort(key=lambda f: (-f[0], f[1]))
        clusters: List[Tuple[float, List[Tuple[float, str]]]] = []
        for y, x, t in frags:
            if clusters and abs(clusters[-1][0] - y) <= y_tol:
                clusters[-1][1].append((x, t))
            else:
                clusters.append((y, [(x, t)]))
        for y, items in clusters:
            items.sort()
            rows.append(Row([Token(x, t) for x, t in items], f"p{p_idx}:y{y:.1f}", p_idx))
    return rows


# --------------------------------------------------------------------------- helpers

def _is_label(text: str) -> bool:
    """Column labels such as 'Sl No.', 'USN', 'Name' - including merged cells like 'Sl No.   USN'."""
    u = re.sub(r"\s+", " ", text.upper()).strip()
    return u in LABEL_TOKENS or "USN" in u.split() or u.startswith("SL NO") or u.startswith("SL.NO")


def _is_meta_row(row: Row) -> bool:
    u = row.text.upper()
    return any(m in u for m in META_MARKERS)


def _nearest(columns: List[CourseColumn], x: float) -> Optional[CourseColumn]:
    if not columns:
        return None
    return min(columns, key=lambda c: abs(c.center - x))


def _to_number(text: Optional[str]) -> Optional[float]:
    if text is None:
        return None
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def _parse_meta(row: Row, meta: Dict[str, Any]) -> None:
    txt = re.sub(r"\s+", " ", row.text)
    m = re.search(r"Semester\s*:\s*([IVX]+)\b", txt, re.IGNORECASE)
    if m and "semester_label" not in meta:
        meta["semester_label"] = ROMAN.get(m.group(1).upper())
    m = re.search(r"Academic Year\s*:\s*(\d{4})\s*-\s*(\d{2,4})", txt, re.IGNORECASE)
    if m and "academic_year" not in meta:
        meta["academic_year"] = f"{m.group(1)}-{m.group(2)[-2:]}"
    m = re.search(r"Branch/Dept\s*:\s*(.+?)(?:\s+Academic Year|$)", txt, re.IGNORECASE)
    if m and "branch_dept" not in meta:
        meta["branch_dept"] = m.group(1).strip()
    m = re.search(r"([A-Za-z][A-Za-z\- ]*\d{4})\s+Examination", txt)
    if m and "exam_session" not in meta:
        meta["exam_session"] = m.group(1).strip()


def _build_course_layout(header_rows: List[Row], gr_row: Row,
                         anomalies: List[Dict[str, Any]]) -> List[CourseColumn]:
    gr_xs = sorted(t.x for t in gr_row.tokens if t.text.upper() == "GR")
    gp_xs = sorted(t.x for t in gr_row.tokens if t.text.upper() == "GP")
    cols: List[CourseColumn] = []
    for i, gx in enumerate(gr_xs):
        nxt = gr_xs[i + 1] if i + 1 < len(gr_xs) else float("inf")
        gps = [p for p in gp_xs if gx < p < nxt]
        cols.append(CourseColumn(gr_x=gx, gp_x=gps[0] if gps else None))
        if not gps:
            anomalies.append({"type": "gr_without_gp_header", "ref": gr_row.ref, "detail": f"GR at x={gx}"})

    content = [r for r in header_rows if not _is_meta_row(r)]

    # Course-code row: the header row with the most code-like tokens.
    code_row = None
    best = 0
    for r in content:
        n = sum(1 for t in r.tokens if is_code_like(t.text))
        if n > best:
            best, code_row = n, r
    credit_row = None
    best = 0
    for r in content:
        n = sum(1 for t in r.tokens if is_ltps(t.text))
        if n > best:
            best, credit_row = n, r

    if code_row is not None:
        for t in code_row.tokens:
            if _is_label(t.text):
                continue
            c = _nearest(cols, t.x)
            if c is None:
                continue
            if c.code is not None:
                anomalies.append({"type": "duplicate_code_in_column", "ref": code_row.ref,
                                  "detail": f"{c.code} vs {t.text}"})
                continue
            c.code = t.text.strip()
    if credit_row is not None:
        for t in credit_row.tokens:
            if is_ltps(t.text):
                c = _nearest(cols, t.x)
                if c is not None and c.ltps is None:
                    c.ltps = t.text.strip()
    for r in content:
        if r is code_row or r is credit_row:
            continue
        for t in r.tokens:
            if _is_label(t.text) or t.text.upper() in ("GR", "GP"):
                continue
            c = _nearest(cols, t.x)
            if c is not None:
                c.title_parts.append(t.text)

    for c in cols:
        if c.code is None:
            anomalies.append({"type": "missing_course_code", "ref": gr_row.ref, "detail": f"GR at x={c.gr_x}"})
        if c.ltps is None:
            anomalies.append({"type": "missing_ltps", "ref": gr_row.ref, "detail": f"code={c.code}"})
    return cols


# --------------------------------------------------------------------------- main parser

def parse_rows(rows: List[Row], mode: str, source_path: str) -> ExtractionResult:
    col_tol = 0.01 if mode == "excel" else 20.0
    meta: Dict[str, Any] = {}
    anomalies: List[Dict[str, Any]] = []
    course_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    header_buf: List[Row] = []
    layout_kind: Optional[str] = None
    cols: List[CourseColumn] = []
    pages_courses = pages_summary = 0

    for row in rows:
        _parse_meta(row, meta)
        up = row.text.upper()
        labels = [t.text.upper() for t in row.tokens]

        if labels.count("GR") >= 1 and labels.count("GP") >= 1 and all(
                l in ("GR", "GP") for l in labels):
            cols = _build_course_layout(header_buf, row, anomalies)
            layout_kind = "course"
            pages_courses += 1
            header_buf = []
            continue
        if "CRDT ACQ" in up and "SGPA" in up:
            layout_kind = "summary"
            pages_summary += 1
            header_buf = []
            continue

        usn_tok = next((t for t in row.tokens if is_usn(t.text)), None)
        if usn_tok is None:
            if "SIGNATURE" in up:
                header_buf = []
            else:
                header_buf.append(row)
            continue
        header_buf = []

        if layout_kind is None:
            anomalies.append({"type": "student_row_before_header", "ref": row.ref, "detail": usn_tok.text})
            continue

        after = [t for t in row.tokens if t.x > usn_tok.x]
        if layout_kind == "summary":
            _parse_summary_row(row, usn_tok, after, summary_rows, anomalies)
        else:
            _parse_course_row(row, usn_tok, after, cols, col_tol, mode, course_rows, anomalies)

    for r in course_rows + summary_rows:
        r["source_mode"] = mode
    return ExtractionResult(source_path, mode, meta, course_rows, summary_rows, anomalies,
                            pages_courses, pages_summary)


def _parse_summary_row(row: Row, usn_tok: Token, after: List[Token],
                       out: List[Dict[str, Any]], anomalies: List[Dict[str, Any]]) -> None:
    rec: Dict[str, Any] = {"usn_raw": usn_tok.text.strip().upper(), "source_ref": row.ref,
                           "summary_status": "ok"}
    if any(t.text.strip().upper() == "TAL" for t in after):
        rec["summary_status"] = "pending_TAL"
        for f in SUMMARY_FIELDS:
            rec[f] = None
        out.append(rec)
        return
    nums = [n for t in after if (n := _to_number(t.text)) is not None]
    if len(nums) < len(SUMMARY_FIELDS):
        rec["summary_status"] = "incomplete"
        anomalies.append({"type": "summary_incomplete", "ref": row.ref,
                          "detail": f"{rec['usn_raw']}: {len(nums)} numeric values"})
        for f in SUMMARY_FIELDS:
            rec[f] = None
        out.append(rec)
        return
    for f, v in zip(SUMMARY_FIELDS, nums[:len(SUMMARY_FIELDS)]):
        rec[f] = v
    out.append(rec)


def _parse_course_row(row: Row, usn_tok: Token, after: List[Token], cols: List[CourseColumn],
                      col_tol: float, mode: str, out: List[Dict[str, Any]],
                      anomalies: List[Dict[str, Any]]) -> None:
    if not cols:
        anomalies.append({"type": "course_row_without_columns", "ref": row.ref, "detail": usn_tok.text})
        return
    first_x = min(c.gr_x for c in cols)

    positions: List[Tuple[float, CourseColumn, str]] = []
    for c in cols:
        positions.append((c.gr_x, c, "GR"))
        if c.gp_x is not None:
            positions.append((c.gp_x, c, "GP"))

    cells: Dict[Tuple[int, str], str] = {}
    for t in after:
        x, c, kind = min(positions, key=lambda p: abs(p[0] - t.x))
        if abs(x - t.x) > col_tol:
            if t.x < first_x - col_tol:
                continue  # name text
            anomalies.append({"type": "unmapped_token", "ref": row.ref,
                              "detail": f"{usn_tok.text}: '{t.text}' at x={t.x:.1f}"})
            continue
        key = (id(c), kind)
        if key in cells:
            cells[key] = cells[key] + " " + t.text   # PDF: split fragment in same cell
        else:
            cells[key] = t.text

    for idx, c in enumerate(cols):
        gr = normalize_grade(cells.get((id(c), "GR")))
        gp = normalize_grade(cells.get((id(c), "GP")))
        if gr is None and gp is None:
            continue
        if gr is None:
            anomalies.append({"type": "gp_without_grade", "ref": row.ref,
                              "detail": f"{usn_tok.text} {c.code}: GP={gp}"})
            continue
        # A token that is not a known grade/status code is never stored as a grade:
        # in damaged PDF-to-Excel conversions such tokens are name text or values
        # shifted from a neighbouring column. It is logged (text redacted later by
        # the builder) and the missing row makes the student-term fail the strict
        # credit/GP reconciliation in validation.py, so nothing is silently lost.
        # Every code seen in the 28 source files is in the known vocabulary.
        if not looks_like_grade(gr):
            anomalies.append({"type": "non_grade_token", "ref": row.ref,
                              "detail": f"{usn_tok.text} {c.code}: '{gr}' (GP={'present' if gp else 'blank'})"})
            continue
        out.append({
            "usn_raw": usn_tok.text.strip().upper(),
            "course_code_raw": c.code,
            "course_title": c.title,
            "ltps": c.ltps,
            "credits_header": (parse_ltps(c.ltps) or {}).get("credits") if c.ltps else None,
            "grade_raw": gr,
            "gp_raw": gp,
            "column_index": idx,
            "source_ref": row.ref,
        })


def extract_file(path: str) -> ExtractionResult:
    mode = "pdf" if path.lower().endswith(".pdf") else "excel"
    rows = read_pdf_rows(path) if mode == "pdf" else read_excel_rows(path)
    return parse_rows(rows, mode, path)
