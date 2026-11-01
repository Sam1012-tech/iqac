"""
parser.py - Robust MSRIT Grade Sheet Parser for NBA SAR Criterion 4.

Scans semester result sheets (Excel .xlsx/.xls and PDF) for MSRIT grade summary tables,
extracts student USNs, Credits Acquired, Credits Registered, SGPA, and CGPA,
filters by target cohort, and computes:
  - Z: Total appeared (registered) in the term
  - Y: Successful students (Credits Acquired == Credits Registered and CGPA >= 4.0)
  - X: Mean CGPA of successful students
  - API: Academic Performance Index = X * (Y / Z)
"""

import os
import glob
import re
from typing import Dict, List, Optional, Any, Tuple
import openpyxl

# Regex pattern for USN: matches 1MS, 2-digit cohort, 2-letter branch, 3-digit serial, and optional -T or -D suffix
USN_PATTERN = re.compile(r'(1MS(\d{2})[A-Z]{2}\d{3}(?:-[TD])?)', re.IGNORECASE)
# Simpler USN regex matching the exact SAR specification
USN_CORE_PATTERN = re.compile(r'1MS(\d{2})[A-Z]{2}\d{3}')

# Semester Roman/Arabic numeral mappings
ROMAN_TO_INT = {
    '1': 1, 'I': 1,
    '2': 2, 'II': 2,
    '3': 3, 'III': 3,
    '4': 4, 'IV': 4,
    '5': 5, 'V': 5,
    '6': 6, 'VI': 6,
    '7': 7, 'VII': 7,
    '8': 8, 'VIII': 8,
}


def detect_semester_from_filename(filename: str) -> Optional[int]:
    """
    Extract semester integer (1-8) from filename like 'CS_UG_II_SEM.xlsx' or 'CS1_UG_1_SEM.xlsx'.
    """
    clean_name = os.path.basename(filename).upper()
    # Pattern matching Roman numerals or digits before _SEM or SEM
    m = re.search(r'(?:UG_|_)?(VIII|VII|VI|IV|V|III|II|I|\d+)(?:_SEM|SEM)', clean_name)
    if m:
        token = m.group(1)
        if token in ROMAN_TO_INT:
            return ROMAN_TO_INT[token]
        try:
            val = int(token)
            if 1 <= val <= 8:
                return val
        except ValueError:
            pass
    # Secondary fallback check
    for roman, sem_num in sorted(ROMAN_TO_INT.items(), key=lambda x: -len(x[0])):
        if f'_{roman}_SEM' in clean_name or f'_{roman}SEM' in clean_name:
            return sem_num
    return None


def detect_cohort_from_folder(folder_path: str) -> Optional[str]:
    """
    Extract 2-digit entry cohort year from folder name like 'RESULT_SHEETS_21_to_25' -> '21'.
    """
    folder_name = os.path.basename(os.path.normpath(folder_path))
    m = re.search(r'RESULT_SHEETS_(\d{2})_to_', folder_name, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def parse_excel_summary(filepath: str, target_cohort: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Fast streaming parser for MSRIT grade summary tables in Excel (.xlsx) using openpyxl read_only.
    Locates the summary header containing 'CRDT ACQ' and 'SGPA', dynamically detects column indices,
    filters by target_cohort and lateral entrants (semesters >= 3), and computes X, Y, Z, and API.
    """
    sem_num = detect_semester_from_filename(filepath)
    semester_num = sem_num if sem_num is not None else 1

    try:
        wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
        ws = wb.active
    except Exception as e:
        print(f"Error opening Excel file {filepath}: {e}")
        return None

    header_found = False
    col_usn = 1
    col_c_acq = 3
    col_c_reg = 6
    col_sgpa = 8
    col_cgpa = 18

    students = []
    
    for row in ws.iter_rows(values_only=True):
        if not header_found:
            row_str = ' '.join(str(v) for v in row if v is not None).upper()
            if 'CRDT ACQ' in row_str and 'SGPA' in row_str:
                header_found = True
                # Dynamically locate columns from header
                for c_idx, val in enumerate(row):
                    if val is None:
                        continue
                    v_str = str(val).upper().replace('\n', ' ').strip()
                    if 'USN' in v_str:
                        col_usn = c_idx
                    elif 'CRDT ACQ' in v_str:
                        col_c_acq = c_idx
                    elif 'CRDT REGD' in v_str:
                        col_c_reg = c_idx
                    elif 'SGPA' in v_str:
                        col_sgpa = c_idx
                    elif 'CGPA' in v_str:
                        col_cgpa = c_idx
            continue

        # Extract rows below header
        # Check USN in the row
        usn_val = None
        cohort = None
        if len(row) > col_usn and row[col_usn]:
            m = USN_PATTERN.search(str(row[col_usn]).strip())
            if m:
                usn_val = m.group(1).upper()
                cohort = m.group(2)
        if not usn_val:
            for cell in row:
                if cell and isinstance(cell, str):
                    m = USN_PATTERN.search(cell.strip())
                    if m:
                        usn_val = m.group(1).upper()
                        cohort = m.group(2)
                        break
        if not usn_val:
            continue

        # Cohort and Lateral Entry Filter
        if target_cohort is not None:
            is_regular = (cohort == str(target_cohort))
            try:
                next_cohort = f"{(int(target_cohort) + 1):02d}"
            except ValueError:
                next_cohort = ""
            is_lateral = (cohort == next_cohort and bool(re.search(r'[A-Z]{2}4\d{2}', usn_val)))
            is_target = is_regular or (is_lateral if semester_num >= 3 else False)
            if not is_target:
                continue

        # Extract numeric credits and GPAs
        c_acq, c_reg, sgpa, cgpa = None, None, None, None
        max_needed_col = max(col_c_acq, col_c_reg, col_sgpa, col_cgpa)
        if len(row) > max_needed_col:
            try:
                c_acq = float(row[col_c_acq])
                c_reg = float(row[col_c_reg])
                sgpa = float(row[col_sgpa])
                cgpa = float(row[col_cgpa])
            except (ValueError, TypeError, IndexError):
                pass

        if c_acq is None or c_reg is None or cgpa is None:
            # Fallback: parse numeric tokens in row
            nums = []
            for c in row:
                if c is not None:
                    try:
                        nums.append(float(c))
                    except ValueError:
                        pass
            if len(nums) >= 8:
                c_acq = nums[-9] if len(nums) >= 9 else nums[0]
                c_reg = nums[-8] if len(nums) >= 9 else nums[1]
                sgpa = nums[-7] if len(nums) >= 9 else nums[2]
                cgpa = nums[-2]
            else:
                continue

        is_successful = (c_acq == c_reg and cgpa >= 4.0)
        students.append({
            'usn': usn_val,
            'cohort': cohort,
            'c_acq': c_acq,
            'c_reg': c_reg,
            'sgpa': sgpa,
            'cgpa': cgpa,
            'successful': is_successful
        })

    wb.close()

    if not header_found:
        return None

    z = len(students)
    successful_students = [s for s in students if s['successful']]
    y = len(successful_students)
    cgpa_list = [s['cgpa'] for s in successful_students]
    x = sum(cgpa_list) / y if y > 0 else 0.0
    api = x * (y / z) if z > 0 else 0.0

    return {
        'filepath': filepath,
        'filename': os.path.basename(filepath),
        'semester': sem_num,
        'cohort': target_cohort,
        'Z': z,
        'Y': y,
        'X': round(x, 4),
        'API': round(api, 4),
        'students': students,
        'success_rate_pct': round((y / z * 100), 2) if z > 0 else 0.0
    }


def parse_pdf_summary(filepath: str, target_cohort: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Parser for MSRIT grade summary tables from PDF reports using pypdf.
    Filters by target_cohort and lateral entrants (semesters >= 3).
    """
    sem_num = detect_semester_from_filename(filepath)
    semester_num = sem_num if sem_num is not None else 1

    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        print("pypdf is required to parse PDF result sheets.")
        return None

    try:
        reader = PdfReader(filepath)
    except Exception as e:
        print(f"Error opening PDF file {filepath}: {e}")
        return None

    lines = []
    for page in reader.pages:
        txt = page.extract_text() or ''
        for line in txt.splitlines():
            lines.append(line.strip())

    summary_started = False
    students = []

    for line in lines:
        if 'CRDT ACQ' in line and 'SGPA' in line:
            summary_started = True
            continue
        if not summary_started:
            continue

        m = USN_PATTERN.search(line)
        if m:
            usn_val = m.group(1).upper()
            cohort = m.group(2)
            if target_cohort is not None:
                is_regular = (cohort == str(target_cohort))
                try:
                    next_cohort = f"{(int(target_cohort) + 1):02d}"
                except ValueError:
                    next_cohort = ""
                is_lateral = (cohort == next_cohort and bool(re.search(r'[A-Z]{2}4\d{2}', usn_val)))
                is_target = is_regular or (is_lateral if semester_num >= 3 else False)
                if not is_target:
                    continue
            
            # Numeric tokens follow the student name at end of line
            tail = line[m.end():].strip()
            tokens = tail.split()
            # The tokens end with: c_acq, c_reg, sgpa, tgp_prv, tcre_prev, cuml_pts, cuml_crdts, cgpa, cuml_reg
            # Usually: parts[-9]=c_acq, parts[-8]=c_reg, parts[-7]=sgpa, parts[-2]=cgpa
            numeric_tokens = []
            for tok in tokens:
                try:
                    num = float(tok)
                    numeric_tokens.append(num)
                except ValueError:
                    pass
            
            if len(numeric_tokens) >= 8:
                c_acq = numeric_tokens[-9] if len(numeric_tokens) >= 9 else numeric_tokens[-8]
                c_reg = numeric_tokens[-8] if len(numeric_tokens) >= 9 else numeric_tokens[-7]
                sgpa = numeric_tokens[-7] if len(numeric_tokens) >= 9 else numeric_tokens[-6]
                cgpa = numeric_tokens[-2]
                is_successful = (c_acq == c_reg and cgpa >= 4.0)
                students.append({
                    'usn': usn_val,
                    'cohort': cohort,
                    'c_acq': c_acq,
                    'c_reg': c_reg,
                    'sgpa': sgpa,
                    'cgpa': cgpa,
                    'successful': is_successful
                })

    if not summary_started:
        return None

    z = len(students)
    successful_students = [s for s in students if s['successful']]
    y = len(successful_students)
    cgpa_list = [s['cgpa'] for s in successful_students]
    x = sum(cgpa_list) / y if y > 0 else 0.0
    api = x * (y / z) if z > 0 else 0.0

    return {
        'filepath': filepath,
        'filename': os.path.basename(filepath),
        'semester': sem_num,
        'cohort': target_cohort,
        'Z': z,
        'Y': y,
        'X': round(x, 4),
        'API': round(api, 4),
        'students': students,
        'success_rate_pct': round((y / z * 100), 2) if z > 0 else 0.0
    }


def parse_semester_file(filepath: str, target_cohort: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Parse a semester result sheet (either .xlsx or .pdf).
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext in ('.xlsx', '.xls'):
        return parse_excel_summary(filepath, target_cohort=target_cohort)
    elif ext == '.pdf':
        return parse_pdf_summary(filepath, target_cohort=target_cohort)
    return None


def scan_all_batch_folders(base_dir: str = '.') -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Scan all RESULT_SHEETS_* folders in base_dir and parse summary metrics for each semester.
    Returns:
      {
         '21': { 1: result_sem1, 2: result_sem2, ... },
         '22': { 1: result_sem1, 2: result_sem2, ... },
         ...
      }
    """
    folder_pattern = os.path.join(base_dir, 'RESULT_SHEETS_*')
    folders = sorted(glob.glob(folder_pattern))
    all_results: Dict[str, Dict[int, Dict[str, Any]]] = {}

    for folder in folders:
        if not os.path.isdir(folder):
            continue
        cohort = detect_cohort_from_folder(folder)
        if not cohort:
            continue
        if cohort not in all_results:
            all_results[cohort] = {}

        # Look for xlsx, xls, and pdf files
        files = sorted(glob.glob(os.path.join(folder, '*.xlsx')) +
                       glob.glob(os.path.join(folder, '*.pdf')) +
                       glob.glob(os.path.join(folder, '*.xls')))

        for f in files:
            sem = detect_semester_from_filename(f)
            if sem is None:
                continue
            
            # Prefer xlsx over pdf if both exist for same semester
            if sem in all_results[cohort] and f.lower().endswith('.pdf'):
                continue
                
            res = parse_semester_file(f, target_cohort=cohort)
            if res and res['Z'] > 0:
                all_results[cohort][sem] = res

    return all_results
