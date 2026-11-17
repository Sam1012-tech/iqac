"""Paths and constants for the ML layer."""

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

RESULT_SHEETS_GLOB = "RESULT_SHEETS_*"
SUPPORTED_EXTENSIONS = (".xlsx", ".pdf")

ML_DATA_DIR = os.path.join(PROJECT_ROOT, "ml_data")
ML_QUARANTINE_DIR = os.path.join(ML_DATA_DIR, "quarantine")
ML_REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports", "ml")

# Consolidated summary workbook maintained by the department (CA/CR/SGPA/CGPA per
# semester). Used only as an independent cross-check of the summary blocks.
CONSOLIDATED_SUMMARY_XLSX = os.path.join(PROJECT_ROOT, "data", "raw", "21-25.xlsx")

# Lateral-entry students carry serial numbers >= 400 in their USN.
LATERAL_SERIAL_MIN = 400

# Tolerances used by validation.
SGPA_TOLERANCE = 0.006   # SGPA is printed with 2 decimals
CGPA_TOLERANCE = 0.006

# A file whose course-level values land under the wrong course columns for more
# than this share of complete student-terms is quarantined as a whole
# (observed: 0.7% max for clean files vs 91.9% for the damaged cohort-23 Sem I sheet).
FILE_MISASSIGNMENT_THRESHOLD = 0.10

# A file in which fewer than this share of student-terms (with course rows) pass
# strict validation is treated as a systematic layout failure; its course-level
# data is quarantined as a whole (clean files: >= 91.8%; damaged cohort-23
# Sem I sheet: 1.7%; cohort-24 Sem I with missing pages: 61%).
FILE_MIN_VALIDATED_SHARE = 0.50
