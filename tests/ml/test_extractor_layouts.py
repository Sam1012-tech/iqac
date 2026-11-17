"""Layout tests on synthetic sheets (no real student data)."""

from src.ml.course_extractor import Row, Token, parse_rows


def R(ref, *cells):
    return Row([Token(float(x), t) for x, t in cells], ref, 1)


def _summary_page(ref0, *students):
    rows = [R(f"{ref0}a", (0, "Sl No."), (1, "USN"), (2, "Name"), (3, "CRDT ACQ IN CRNT SEM"),
              (6, "CRDT REGD IN CRNT SEM"), (8, "SGPA"), (10, "TGP PRV"), (12, "TCRE PREV"),
              (14, "CUML PNTS"), (16, "CUML CRDTS"), (18, "CGPA"), (20, "CUML REG CRDTS"))]
    for i, (usn, vals) in enumerate(students):
        cells = [(0, str(i + 1)), (1, usn), (2, "STUDENT NAME")]
        cells += [(x, v) for x, v in zip([3, 6, 8, 10, 12, 14, 16, 18, 20], vals)]
        rows.append(R(f"{ref0}{i}", *cells))
    return rows


def test_codes_on_label_row_and_values_by_column():
    rows = [
        R("r1", (0, "No of Pages : 2"), (4, "M.S. RAMAIAH INSTITUTE")),
        R("r2", (0, "Semester :   III   Course : B.E   Academic Year :2022-2023")),
        R("r3", (0, "Sl No."), (1, "USN"), (2, "Name"), (3, "CS32"), (6, "CS33")),
        R("r4", (3, "Digital Design"), (6, "Data Structures")),
        R("r5", (3, "3:0:1:0"), (6, "3:0:0:0")),
        R("r6", (3, "GR"), (5, "GP"), (6, "GR"), (7, "GP")),
        R("r7", (0, "1"), (1, "1MS21CS001"), (2, "STUDENT ONE"), (3, "O"), (5, "40"), (6, "F"), (7, "0")),
        R("r8", (0, "2"), (1, "1MS21CS002"), (2, "STUDENT TWO"), (6, "NE")),
    ]
    res = parse_rows(rows, "excel", "synthetic.xlsx")
    assert res.meta["semester_label"] == 3 and res.meta["academic_year"] == "2022-23"
    got = {(r["usn_raw"], r["course_code_raw"]): (r["grade_raw"], r["gp_raw"], r["credits_header"])
           for r in res.course_rows}
    assert got == {("1MS21CS001", "CS32"): ("O", "40", 4),
                   ("1MS21CS001", "CS33"): ("F", "0", 3),
                   ("1MS21CS002", "CS33"): ("NE", None, 3)}
    # blank cells create no record (no silent pass/fail)
    assert ("1MS21CS002", "CS32") not in got


def test_code_row_above_label_row_and_merged_label_cell():
    rows = [
        R("r1", (0, "Semester :   IV")),
        R("r2", (0, "Sl No.      USN"), (3, "CS41"), (6, "CS42")),
        R("r3", (3, "Numerical"), (6, "Microcontrollers")),
        R("r4", (3, "2:1:0:0"), (6, "2:0:1:0")),
        R("r5", (3, "GR"), (5, "GP"), (6, "GR"), (7, "GP")),
        R("r6", (0, "1"), (1, "1MS21CS003"), (2, "X Y"), (3, "A"), (5, "24"), (6, "B"), (7, "18")),
    ]
    res = parse_rows(rows, "excel", "synthetic.xlsx")
    codes = sorted(r["course_code_raw"] for r in res.course_rows)
    assert codes == ["CS41", "CS42"]
    assert not any(a["type"] == "duplicate_code_in_column" for a in res.anomalies)


def test_name_text_in_grade_column_is_never_stored_as_grade():
    rows = [
        R("r1", (0, "Sl No."), (1, "USN"), (2, "Name"), (3, "AECP17"), (5, "CV14")),
        R("r2", (3, "1:0:0:0"), (5, "3:0:0:0")),
        R("r3", (3, "GR"), (4, "GP"), (5, "GR"), (6, "GP")),
        R("r4", (0, "1"), (1, "1MS23CS010-T"), (2, "FIRST"), (3, "SURNAME"), (5, "A"), (6, "24")),
    ]
    res = parse_rows(rows, "excel", "synthetic.xlsx")
    assert [(r["course_code_raw"], r["grade_raw"]) for r in res.course_rows] == [("CV14", "A")]
    assert any(a["type"] == "non_grade_token" for a in res.anomalies)


def test_pdf_positional_mapping_with_blank_cells():
    rows = [
        R("p1:y700", (326.4, "CS32"), (411.4, "CS33"), (496.5, "AM31")),
        R("p1:y633", (322.4, "3:0:1:0"), (407.5, "3:0:0:0"), (492.5, "0:0:0:0")),
        R("p1:y619", (310.6, "GR"), (353.5, "GP"), (395.7, "GR"), (438.5, "GP"), (480.7, "GR"), (523.5, "GP")),
        # AM31 blank for this student; grade x positions jitter by a few points
        R("p1:y602", (50.6, "26"), (73.7, "1MS22CS027"), (144.6, "SOME NAME"), (315.0, "O"), (355.9, "40"),
          (397.7, "A+"), (440.9, "27")),
    ]
    res = parse_rows(rows, "pdf", "synthetic.pdf")
    got = {r["course_code_raw"]: (r["grade_raw"], r["gp_raw"]) for r in res.course_rows}
    assert got == {"CS32": ("O", "40"), "CS33": ("A+", "27")}


def test_summary_rows_and_tal():
    rows = _summary_page("s", ("1MS21CS001", ["20", "20", "8.8", "0", "0", "176", "20", "8.8", "20"]))
    rows.append(R("s9", (0, "2"), (1, "1MS21CS002"), (2, "N"), (3, "TAL"), (6, "TAL")))
    res = parse_rows(rows, "excel", "synthetic.xlsx")
    by = {r["usn_raw"]: r for r in res.summary_rows}
    assert by["1MS21CS001"]["credits_acquired"] == 20 and by["1MS21CS001"]["cuml_points"] == 176
    assert by["1MS21CS002"]["summary_status"] == "pending_TAL"
    assert by["1MS21CS002"]["sgpa"] is None   # TAL is never converted to a number
