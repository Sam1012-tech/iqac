# Data Dictionary: IQAC-NBA-Decision-Support

This document outlines the fields and classifications present in the processed master datasets. No actual student USNs or identifying personal information (PII) are stored in this documentation.

## Entry and Completeness Classifications

### Entry_Type
- **Regular**: Student entered in Semester 1.
- **Diploma**: Student entered in Semester 3 (Lateral Entry).
- **Unknown**: Student's semester record pattern does not align cleanly with either Regular or Diploma pathways.

### Data_Status
- **Complete**: The student has all expected semester records (Sem 1-8 for Regular, Sem 3-8 for Diploma).
- **Inconsistent**: The student is missing records for some expected semesters or their entry pattern is unrecognized.

### Expected_Start_Semester
- **Regular students**: 1
- **Diploma students**: 3
- **Unknown/Inconsistent students**: `NaN` (Unknown)

### Expected_Semester_Count
- **Regular students**: 8
- **Diploma students**: 6
- **Unknown/Inconsistent students**: `NaN` (Unknown)

### Available_Semester_List
- A list of semesters actually present in the source data for the student (e.g., `[1, 2, 3, 4, 5, 6, 7, 8]`).

### Classification Logic Summary
- **Regular + Complete** = Semesters 1–8 available.
- **Diploma + Complete** = Semesters 3–8 available AND Semesters 1–2 absent.
- **Unknown + Inconsistent** = Any other semester pattern.
*Missing or unavailable semesters are strictly retained as absent and are NOT automatically treated as backlogs.*

---

## Result Status and Backlog Logic

### Result_Status
- **NOBL TRUE**: The student passed all subjects (No Backlog).
- **NOBL FALSE**: The student failed one or more subjects (Backlog).
- **TAL**: To Be Announced. Indicates results have not yet been published for this semester block.
- **Unknown**: Missing, blank, or unresolved NOBL value in the source data.

### TAL Handling
- **TAL** means "To Be Announced".
- **TAL** must not be converted to `0`.
- **TAL** must not be treated as `NOBL FALSE`.
- **TAL** must not count as a backlog.
- **TAL** is excluded from resolved NOBL percentage denominators.

### Unknown Status Handling
- Missing or unresolved `NOBL` values are represented as **Unknown**.
- An **Unknown** status must not automatically trigger a backlog classification.

### Ever_Had_Backlog
This boolean metric determines if the student ever had a backlog during their available academic history.
- **True**: Student has at least one applicable semester with `NOBL FALSE`.
- **False**: All applicable observed semesters have `NOBL TRUE`, and there are no unresolved or TAL statuses.
- **NaN**: Insufficient or unresolved information (e.g., student has some `NOBL TRUE` but also some `Unknown` or `TAL` semesters).

*Note: TAL and missing/unavailable semesters are not counted as backlogs.*
