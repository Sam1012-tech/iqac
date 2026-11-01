# Architecture & Local Deployment Guide: IQAC-NBA Decision Support

## 1. Why 1200 Was Showing & How It Was Fixed

### Root Cause
In earlier dashboard implementations, when a semester summary dataset (e.g. `21-25_semester_summary.csv`) containing rows for Semesters 1 through 8 was uploaded, the dashboard was performing a `.sum()` operation on the `total_students` column across all semesters ($144 + 144 + 143 + 143 + 143 + 141 + 141 + 141 = 1136 \approx 1200$).

### Fix Applied
We updated the metrics extraction logic in `dashboard/app.py`:
- **Semester Summary Files**: The total student count is now dynamically derived using the single cohort size from the latest semester (`df['total_students'].iloc[0]`) rather than summing across semesters.
- **Student Master Files**: Uses unique student count `df['usn'].nunique()` or `len(df)`.
- **Pass % without & with Backlogs**: Dynamically computed per cohort based on resolved `NOBL` flags (`NOBL TRUE` vs `NOBL FALSE`).

---

## 2. Technical Architecture & Tech Stack

This project is built using modern Python data science and web technologies:

| Layer / Aspect | Technology | Description |
| :--- | :--- | :--- |
| **Frontend UI** | **Streamlit** | Interactive web application framework for data apps |
| **Data Processing** | **Pandas** | High-performance data structures, aggregations, and cleaning |
| **Numerical Computing** | **NumPy** | Vectorized array operations and mathematical metrics |
| **File Parsing** | **OpenPyXL / CSV** | Support for reading `.xlsx`, `.xls`, and `.csv` student records |
| **Accreditation Logic** | **NBA SAR Criterion 4** | Automated calculations for ER (Enrolment Ratio), SR (Success Rate), and API (Academic Performance Index) |

---

## 3. How to Run Locally

Yes, this application is fully configured to run locally on your system.

### Step-by-Step Local Setup

1. **Navigate to project root directory**:
   ```bash
   cd c:\Sam\iqac\iqac-nba-decision-support
   ```

2. **Activate Virtual Environment** (if `.venv` exists):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install Dependencies** (if needed):
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Streamlit Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

5. **Access in Browser**:
   Open your browser and navigate to:
   [http://localhost:8501](http://localhost:8501)
