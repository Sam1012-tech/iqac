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

---

## 4. End-to-End System Architecture (Tier-I GAPC V4.0)

An interactive HTML version with pan/zoom and SVG export is available at [`docs/architecture_diagram.html`](file:///c:/Sam/iqac/iqac-nba-decision-support/docs/architecture_diagram.html).

```mermaid
flowchart TB
    %% ── Layer 1: Data Sources ──
    subgraph S_RAW ["1. Raw Data & Admissions Layer"]
        B21["RESULT_SHEETS_21_to_25/<br/>(Cohort 21: Sem I-VIII .xlsx)"]
        B22["RESULT_SHEETS_22_to_26/<br/>(Cohort 22: Sem I-VIII .xlsx/.pdf)"]
        B23["RESULT_SHEETS_23_to_27/<br/>(Cohort 23: Sem I-VI .xlsx)"]
        B24["RESULT_SHEETS_24_to_28/<br/>(Cohort 24: Sem I-IV .xlsx)"]
        B25["RESULT_SHEETS_25_to_29/<br/>(Cohort 25: Sem I-II .xlsx)"]
        ADM["data/admissions.json<br/>- Sanctioned Intake (N=120)<br/>- Annual N1, N2, N4, N5, N6<br/>- Stipulated Graduates (B)<br/>- Fallback Baselines"]
    end

    %% ── Layer 2: Parsing & Ingestion ──
    subgraph S_PARSER ["2. Parser & Ingestion Engine (src/parser.py)"]
        DET_COHORT["detect_cohort_from_folder()<br/>Extracts 2-digit cohort ('21'-'25')"]
        DET_SEM["detect_semester_from_filename()<br/>Roman/Arabic to Int (1-8)"]
        OPENPYXL_STREAM["openpyxl Streaming Reader<br/>(read_only=True, data_only=True)"]
        PYPDF_READER["pypdf Extraction Engine<br/>(Text splitline tokenization)"]
        HEADER_LOC["Dynamic Header Detector<br/>Finds 'CRDT ACQ' & 'SGPA'"]
        USN_REGEX["USN Regex & Suffix Normalizer<br/>1MS(cohort)[A-Z]{2}\d{3}(-[TD])?"]
        LAT_FILTER["VTU Lateral Diploma Filter<br/>Sem 1-2: Regular Only<br/>Sem 3-8: Regular + Lateral (>=400)"]
        NUM_PARSER["Token Numeric Parser<br/>Extracts c_acq, c_reg, sgpa, cgpa"]
        METRICS_CALC["Per-Semester Aggregator<br/>Z = Total Appeared<br/>Y = (c_acq==c_reg & cgpa>=4.0)<br/>X = Mean CGPA of Y<br/>API = X * (Y / Z)"]
    end

    %% ── Layer 3: GAPC V4.0 Computation Engine ──
    subgraph S_CALC ["3. Core GAPC V4.0 Engine (src/calculator.py)"]
        T4A["Table 4A Generator<br/>N, N1, N2, N3, N4 Breakdown<br/>(CAY to CAYm6)"]
        T4B["Table 4B Generator<br/>Multiple Entry/Exit (N5, N6)<br/>(CAY to CAYm6)"]
        T4C["Table 4C Generator<br/>Graduation Matrix (N1..N6)<br/>Years I-IV Progression"]
        T41["Table 4.1.1 (Enrolment Ratio)<br/>ER = ((N1 + N4) / N) * 100<br/>Avg: 99.17% -> 20.00 / 20 Mks"]
        T42["Table 4.2.1 (Success Rate)<br/>SR = (B / A*) * 100<br/>Avg: 92.93% -> 13.94 / 15 Mks"]
        T43["Table 4.3.1 (1st Yr API)<br/>Year 1 / Sem II across 3 Yrs<br/>Avg API: 7.7986 -> 7.80 / 10 Mks"]
        T44["Table 4.4.1 (2nd Yr API)<br/>Year 2 / Sem IV with Lateral<br/>Avg API: 7.6018 -> 7.60 / 10 Mks"]
        T45["Table 4.5.1 (3rd Yr API)<br/>Year 3 / Sem VI with Lateral<br/>Avg API: 7.6944 -> 7.69 / 10 Mks"]
        SCORECARD["Criterion 4 Scorecard Roll-Up<br/>ER + SR + API_1 + API_2 + API_3<br/>Total: 57.03 / 65.00 Marks"]
    end

    %% ── Layer 4: Pipeline & Assertions ──
    subgraph S_CLI ["4. Pipeline CLI Runner (src/main.py)"]
        SCAN["scan_all_batch_folders()"]
        RUN_CALC["Execute Calculation Engine"]
        ASSERT["Strict Assertions<br/>- All 9 Sheets Present<br/>- ER >= 90%, SR >= 90%<br/>- API1, API2, API3 > 7.0<br/>- Total Score 50-65"]
        PRINT_CLI["Rich Boxed Console Tables"]
    end

    %% ── Layer 5: Report Export ──
    subgraph S_EXPORT ["5. Report Exporter (src/exporter.py)"]
        EXCEL_BUILD["openpyxl Multi-Sheet Workbook<br/>- Navy Headers (#1E3A8A)<br/>- Thin Gray Borders<br/>- Auto Column Widths<br/>- Verbatim SAR Footnotes"]
        XLSX_FILE[("reports/NBA_Criterion_4_Final_Tables.xlsx<br/>(9 Sheets Verbatim Submission)")]
    end

    %% ── Layer 6: Presentation UI ──
    subgraph S_UI ["6. Presentation Dashboard (dashboard/app.py)"]
        STREAMLIT["Streamlit Web Server (Port 8501)"]
        KPI_CARDS["Executive KPI Cards<br/>(ER, SR, API1, API2, API3, Total Score)"]
        TAB_SC["Tab 1: Criterion 4 Scorecard<br/>& API Progression Chart"]
        TAB_NBA["Tab 2: Official GAPC V4.0 Tables<br/>(4A, 4B, 4C, 4.1.1, 4.2.1, 4.3.1-4.5.1)<br/>*.astype(str) PyArrow Safe*"]
        TAB_EXP["Tab 3: Batch Data Explorer<br/>Drill-down to USN, SGPA, CGPA"]
        TAB_SIM["Tab 4: Interactive Evaluator<br/>What-if Criterion Simulator"]
        DOWN_BTN["One-Click Excel Download"]
    end

    %% ── Connections / Flows ──
    B21 & B22 & B23 & B24 & B25 --> OPENPYXL_STREAM & PYPDF_READER
    OPENPYXL_STREAM & PYPDF_READER --> DET_COHORT & DET_SEM
    DET_COHORT & DET_SEM --> HEADER_LOC
    HEADER_LOC --> USN_REGEX
    USN_REGEX --> LAT_FILTER
    LAT_FILTER --> NUM_PARSER
    NUM_PARSER --> METRICS_CALC

    METRICS_CALC --> SCAN
    ADM --> RUN_CALC
    SCAN --> RUN_CALC

    RUN_CALC --> T4A & T4B & T4C & T41 & T42 & T43 & T44 & T45
    T41 & T42 & T43 & T44 & T45 --> SCORECARD

    SCORECARD --> ASSERT
    ASSERT --> PRINT_CLI
    ASSERT --> EXCEL_BUILD
    EXCEL_BUILD --> XLSX_FILE

    XLSX_FILE -.-> DOWN_BTN
    METRICS_CALC & T4A & T4B & T4C & T41 & T42 & T43 & T44 & T45 & SCORECARD --> STREAMLIT
    STREAMLIT --> KPI_CARDS & TAB_SC & TAB_NBA & TAB_EXP & TAB_SIM
```

