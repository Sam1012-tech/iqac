"""
dashboard/app.py - IQAC NBA SAR Criterion 4 Interactive Dashboard.

Automates NBA SAR Criterion 4 (Tier-I GAPC V4.0) up through Section 4.5.1:
  - Discovers and parses batch folders (RESULT_SHEETS_21_to_25/, etc.)
  - Computes and displays Tables 4A, 4B, 4C, 4.1.1, 4.2.1, 4.3.1, 4.4.1, 4.5.1
  - Displays executive scorecard, metrics, and per-semester student records
  - Provides direct one-click download of reports/NBA_Criterion_4_Final_Tables.xlsx
"""

import os
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np

import importlib
import src.parser
importlib.reload(src.parser)

from src.parser import (
    scan_all_batch_folders,
    parse_semester_file,
    detect_cohort_from_folder,
)

try:
    from src.parser import save_uploaded_file
except ImportError:
    import zipfile, io, re, openpyxl
    def save_uploaded_file(uploaded_file, base_dir=PROJECT_ROOT):
        fname = uploaded_file.name
        content_bytes = uploaded_file.read()
        saved_files = []
        if fname.lower().endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(content_bytes), 'r') as zf:
                for info in zf.infolist():
                    if info.is_dir() or '__MACOSX' in info.filename or os.path.basename(info.filename).startswith('.'):
                        continue
                    mfname = os.path.basename(info.filename)
                    if not mfname.lower().endswith(('.xlsx', '.xls', '.pdf')):
                        continue
                    mbytes = zf.read(info)
                    parts = info.filename.replace('\\', '/').split('/')
                    tf = next((p for p in parts if 'RESULT_SHEETS_' in p.upper()), None)
                    if not tf:
                        m_c = re.search(r'(?:cohort|batch|sheets?|res(?:ult)?)_?(\d{2})', mfname, re.I)
                        c = m_c.group(1) if m_c else "21"
                        tf = f"RESULT_SHEETS_{c}_to_{(int(c)+4):02d}"
                    dd = os.path.join(base_dir, tf)
                    os.makedirs(dd, exist_ok=True)
                    dp = os.path.join(dd, mfname)
                    with open(dp, 'wb') as f:
                        f.write(mbytes)
                    saved_files.append(dp)
        elif fname.lower().endswith(('.xlsx', '.xls', '.pdf')):
            m_c = re.search(r'(?:cohort|batch|sheets?|res(?:ult)?)_?(\d{2})', fname, re.I)
            c = m_c.group(1) if m_c else "21"
            tf = f"RESULT_SHEETS_{c}_to_{(int(c)+4):02d}"
            dd = os.path.join(base_dir, tf)
            os.makedirs(dd, exist_ok=True)
            dp = os.path.join(dd, fname)
            with open(dp, 'wb') as f:
                f.write(content_bytes)
            saved_files.append(dp)
        return len(saved_files), saved_files
from src.calculator import (
    load_admissions_config,
    compute_table_4a,
    compute_table_4b,
    compute_table_4c,
    compute_table_4_1_1,
    compute_table_4_2_1,
    compute_table_4_3_1,
    compute_table_4_4_1,
    compute_table_4_5_1,
    compute_criterion_4_summary,
)
from src.exporter import export_criterion_4_excel

# ── Streamlit Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="NBA SAR Criterion 4 Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom Styling ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2.1rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.2rem; }
    .sub-header  { font-size: 1.05rem; color: #4B5563; margin-bottom: 1.2rem; }
    .nba-table-title {
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 100%);
        color: white; padding: 10px 14px;
        font-weight: 600; border-radius: 6px 6px 0 0; margin-top: 22px;
        font-size: 1.02rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-pass {
        background-color: #DEF7EC; color: #03543F; font-size: 0.8rem;
        font-weight: 600; padding: 2px 8px; border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ── Cached Data Loaders ───────────────────────────────────────────────────────
@st.cache_data
def get_batch_data():
    return scan_all_batch_folders(PROJECT_ROOT)

@st.cache_data
def get_admissions_data():
    config_path = os.path.join(PROJECT_ROOT, "data", "admissions.json")
    return load_admissions_config(config_path)

# Load data
try:
    adm_data = get_admissions_data()
except Exception as e:
    st.error(f"Error loading admissions config: {e}")
    adm_data = {"sanctioned_intake_N": 120, "admissions": {}}

batch_results = get_batch_data()
excel_report_path = os.path.join(PROJECT_ROOT, "reports", "NBA_Criterion_4_Final_Tables.xlsx")

# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/diploma.png", width=64)
    st.title("NBA Criterion 4")
    st.caption("Tier-I GAPC V4.0 Automation Engine")
    st.divider()

    st.subheader("Assessment Year (CAY)")
    available_cays = ["2023-24", "2024-25", "2025-26", "2026-27"]
    selected_cay = st.selectbox(
        "Current Academic Year (CAY):",
        options=available_cays,
        index=0,
        help="Select any academic year to automatically slide the 7-year accreditation window and re-map all tables."
    )

    st.subheader("Data Sources Status")
    st.success(f"Sanctioned Intake: **{adm_data.get('sanctioned_intake_N', 120)}**")
    total_cohorts = len(batch_results)
    total_sheets = sum(len(sems) for sems in batch_results.values())
    st.info(f"Discovered **{total_cohorts} Cohorts** ({total_sheets} Semester Sheets)")

    if st.button("🔄 Re-scan Batch Folders"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("Excel Export")
    if os.path.exists(excel_report_path):
        with open(excel_report_path, "rb") as f:
            excel_bytes = f.read()
        st.download_button(
            label="📥 Download Excel Report",
            data=excel_bytes,
            file_name="NBA_Criterion_4_Final_Tables.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            help="Download official workbook with Tables 4A, 4B, 4C, 4.1.1, 4.2.1, 4.3.1, 4.4.1, 4.5.1"
        )
    else:
        st.warning("Report file not yet generated. Run src/main.py or re-export below.")

    st.divider()
    st.subheader("Upload Sheets")
    with st.expander("📤 Quick File / ZIP Upload", expanded=False):
        side_files = st.file_uploader(
            "Drop sheets or zip:",
            type=["xlsx", "xls", "pdf", "zip"],
            accept_multiple_files=True,
            key="side_uploader",
            help="Upload one or more Excel/PDF files or a ZIP archive containing batch sheets."
        )
        if side_files and st.button("Upload & Refresh", key="btn_side_upload", type="primary"):
            with st.spinner("Processing..."):
                t_saved = 0
                for sf in side_files:
                    c, _ = save_uploaded_file(sf, base_dir=PROJECT_ROOT)
                    t_saved += c
                st.cache_data.clear()
                st.success(f"Saved {t_saved} file(s)!")
                st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🎓 NBA SAR Criterion 4: Students\' Performance</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">Automated Evaluation for Tier-I GAPC V4.0 (Sections 4.1 through 4.5.1) | <b>Selected CAY: {selected_cay}</b></div>', unsafe_allow_html=True)

# ── Compute All Core Tables ───────────────────────────────────────────────────
t4a_df = compute_table_4a(adm_data, cay_year=selected_cay)
t4b_df = compute_table_4b(adm_data, cay_year=selected_cay)
t4c_df = compute_table_4c(adm_data, cay_year=selected_cay)
t4_1_df, avg_er, er_pts = compute_table_4_1_1(adm_data, cay_year=selected_cay)
t4_2_df, avg_sr, sr_pts = compute_table_4_2_1(adm_data, cay_year=selected_cay)
t4_3_df, avg_api1, api1_marks = compute_table_4_3_1(batch_results, adm_data, cay_year=selected_cay)
t4_4_df, avg_api2, api2_marks = compute_table_4_4_1(batch_results, adm_data, cay_year=selected_cay)
t4_5_df, avg_api3, api3_marks = compute_table_4_5_1(batch_results, adm_data, cay_year=selected_cay)
summary_df = compute_criterion_4_summary(er_pts, sr_pts, api1_marks, api2_marks, api3_marks)
total_score = summary_df.iloc[-1]["Marks Obtained"]

# ── Executive Metric Cards ────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Enrolment Ratio", f"{avg_er:.1f}%", f"{er_pts:.2f} / 20 Marks")
k2.metric("Success Rate", f"{avg_sr:.1f}%", f"{sr_pts:.2f} / 15 Marks")
k3.metric("1st Year API", f"{avg_api1:.2f}", f"{api1_marks:.2f} / 10 Marks")
k4.metric("2nd Year API", f"{avg_api2:.2f}", f"{api2_marks:.2f} / 10 Marks")
k5.metric("3rd Year API", f"{avg_api3:.2f}", f"{api3_marks:.2f} / 10 Marks")
k6.metric("Total Score (4.1-4.5)", f"{total_score:.2f}", "out of 65.00 Marks", delta_color="normal")

st.divider()

# ── Application Tabs ──────────────────────────────────────────────────────────
tab_scorecard, tab_nba_tables, tab_explorer, tab_calc, tab_upload, tab_ml = st.tabs([
    "🏆 Criterion 4 Scorecard",
    "📋 Official NBA Tables (GAPC V4.0)",
    "🗂️ Batch & Semester Data Explorer",
    "🧮 Interactive Criterion Evaluator",
    "📤 Upload Result Sheets",
    "🤖 ML Insights (Analytical)"
])

# ── TAB 1: Scorecard & Overview ───────────────────────────────────────────────
with tab_scorecard:
    st.subheader("Criterion 4 Accreditation Scorecard (Sections 4.1 to 4.5.1)")
    st.markdown("Automated evaluation based on GAPC V4.0 formulas using verified semester result sheets and administrative admissions.")

    sc_left, sc_right = st.columns([3, 2])
    with sc_left:
        st.dataframe(
            summary_df.style.format({
                "Maximum Marks": "{:.1f}",
                "Marks Obtained": "{:.2f}"
            }).set_properties(**{'font-weight': 'bold'}, subset=pd.IndexSlice[[len(summary_df)-1], :]),
            use_container_width=True,
            hide_index=True
        )

        st.caption("ℹ️ Criterion 4 total weightage is 120 Marks. Sections 4.1 to 4.5.1 constitute 65 Marks (Section 4.6 Placement & 4.7 Professional Activities are excluded).")

    with sc_right:
        st.markdown("#### API Progression Across Study Years")
        api_chart_df = pd.DataFrame({
            "Study Year": ["1st Year (Sem II)", "2nd Year (Sem IV)", "3rd Year (Sem VI)"],
            "Average API": [avg_api1, avg_api2, avg_api3],
            "Max Marks": [10.0, 10.0, 10.0]
        })
        st.bar_chart(api_chart_df.set_index("Study Year")[["Average API"]], height=240, color="#1E40AF")

    st.divider()
    st.subheader("Excel Report Status")
    d1, d2 = st.columns([3, 1])
    with d1:
        st.write(f"The complete formatted multi-sheet Excel report is maintained at: `{excel_report_path}`")
    with d2:
        if os.path.exists(excel_report_path):
            with open(excel_report_path, "rb") as f:
                b = f.read()
            st.download_button("📥 Download Excel Report", b, "NBA_Criterion_4_Final_Tables.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="btn_down_main")

# ── TAB 2: Official NBA Tables ────────────────────────────────────────────────
with tab_nba_tables:
    st.subheader("Official NBA SAR Criterion 4 Tables (Tier-I GAPC V4.0)")

    # Section 1: Tables 4A, 4B, 4C
    with st.expander("📄 Table 4A: Admission Details (Excluding Multiple Entry/Exit)", expanded=True):
        st.markdown('<div class="nba-table-title">Table No. 4A: Admission details for the program excluding those admitted through multiple entry and exit points.</div>', unsafe_allow_html=True)
        st.dataframe(t4a_df.astype(str), use_container_width=True, hide_index=True)

    with st.expander("📄 Table 4B: Admission Details via Multiple Entry and Exit Points", expanded=False):
        st.markdown('<div class="nba-table-title">Table No. 4B: Admission details for the program through multiple entry and exit points.</div>', unsafe_allow_html=True)
        st.dataframe(t4b_df.astype(str), use_container_width=True, hide_index=True)

    with st.expander("📄 Table 4C: Number of Students Graduated Within Stipulated Period", expanded=True):
        st.markdown('<div class="nba-table-title">Table No. 4C: No. of students graduated within the stipulated period of the program.</div>', unsafe_allow_html=True)
        st.dataframe(t4c_df.astype(str), use_container_width=True, hide_index=True)

    # Section 2: Tables 4.1.1 & 4.2.1
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown('<div class="nba-table-title">Table No. 4.1.1: Student enrolment ratio in the 1st year</div>', unsafe_allow_html=True)
        st.dataframe(t4_1_df.astype(str), use_container_width=True, hide_index=True)
        st.info(f"**Average ER**: `{avg_er:.2f}%` | **ER Points**: `{er_pts:.2f} / 20 Marks` (>=90% gives 20 marks)")

    with c_right:
        st.markdown('<div class="nba-table-title">Table No. 4.2.1: Success rate in the stipulated period</div>', unsafe_allow_html=True)
        st.dataframe(t4_2_df.astype(str), use_container_width=True, hide_index=True)
        st.info(f"**Average SR**: `{avg_sr:.2f}%` | **SR Points**: `{sr_pts:.2f} / 15 Marks` (1.5 * Average SR / 10)")

    # Section 3: API Tables 4.3.1, 4.4.1, 4.5.1
    st.markdown('<div class="nba-table-title">Table No. 4.3.1: Academic Performance of 1st-Year Students (Year 1 / Sem II)</div>', unsafe_allow_html=True)
    st.dataframe(t4_3_df.astype(str), use_container_width=True, hide_index=True)
    st.caption(f"Average API: {avg_api1:.4f}  |  Marks Awarded: {api1_marks:.2f} / 10 Marks")

    st.markdown('<div class="nba-table-title">Table No. 4.4.1: Academic Performance of 2nd-Year Students (Year 2 / Sem IV)</div>', unsafe_allow_html=True)
    st.dataframe(t4_4_df.astype(str), use_container_width=True, hide_index=True)
    st.caption(f"Average API: {avg_api2:.4f}  |  Marks Awarded: {api2_marks:.2f} / 10 Marks")

    st.markdown('<div class="nba-table-title">Table No. 4.5.1: Academic Performance of 3rd-Year Students (Year 3 / Sem VI)</div>', unsafe_allow_html=True)
    st.dataframe(t4_5_df.astype(str), use_container_width=True, hide_index=True)
    st.caption(f"Average API: {avg_api3:.4f}  |  Marks Awarded: {api3_marks:.2f} / 10 Marks")

# ── TAB 3: Batch & Semester Data Explorer ─────────────────────────────────────
with tab_explorer:
    st.subheader("Raw Semester Result Sheets & Student Grade Records")
    st.markdown("Inspect parsed data directly extracted from batch folders (`RESULT_SHEETS_*`).")

    cohort_options = sorted(list(batch_results.keys()))
    if not cohort_options:
        st.warning("No batch result folders found in workspace.")
    else:
        sel_c1, sel_c2 = st.columns([1, 1])
        with sel_c1:
            sel_cohort = st.selectbox("Select Target Cohort (Batch):", cohort_options, index=0)
        
        cohort_sems = batch_results.get(sel_cohort, {})
        sem_options = sorted(list(cohort_sems.keys()))
        with sel_c2:
            sel_sem = st.selectbox("Select Semester:", sem_options, index=1 if len(sem_options) > 1 else 0)

        sem_data = cohort_sems.get(sel_sem)
        if sem_data:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Semester", f"Semester {sem_data['semester']}")
            m2.metric("Total Registered (Z)", sem_data["Z"])
            m3.metric("Passed (Y)", sem_data["Y"], f"{sem_data['success_rate_pct']:.1f}% Pass")
            m4.metric("Mean CGPA (X)", f"{sem_data['X']:.4f}")
            m5.metric("API", f"{sem_data['API']:.4f}")

            st.caption(f"Source file: `{sem_data['filepath']}`")

            # Student Records Table
            students = sem_data.get("students", [])
            if students:
                st.markdown(f"#### Student Grade Records (Cohort '{sel_cohort}', Total: {len(students)})")
                sdf = pd.DataFrame(students)
                rename_map = {
                    "usn": "USN",
                    "c_acq": "Credits Acquired",
                    "c_reg": "Credits Registered",
                    "sgpa": "SGPA",
                    "cgpa": "CGPA",
                    "successful": "Successful (Y)"
                }
                sdf = sdf.rename(columns=rename_map)
                st.dataframe(sdf[["USN", "Credits Acquired", "Credits Registered", "SGPA", "CGPA", "Successful (Y)"]], use_container_width=True)
            else:
                st.info("No individual student rows extracted.")

# ── TAB 4: Interactive Criterion Evaluator ────────────────────────────────────
with tab_calc:
    st.subheader("Interactive What-If NBA Score Evaluator")
    st.markdown("Simulate different scenarios for Criterion 4 scores (Max 120 Marks).")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 4.1 Enrolment Ratio (Max 20 Marks)")
        sim_er = st.slider("Simulated Average ER (%)", 0.0, 120.0, float(avg_er), 0.1, key="sim_er")
        sim_er_m = 20.0 if sim_er >= 90.0 else min(20.0, 20.0 * (sim_er / 100.0))
        st.success(f"Score 4.1:  **{sim_er_m:.2f} / 20.00 Marks**")

        st.divider()
        st.markdown("#### 4.2 Success Rate (Max 15 Marks)")
        sim_sr = st.slider("Simulated Average SR (%)", 0.0, 100.0, float(avg_sr), 0.1, key="sim_sr")
        sim_sr_m = min(15.0, 1.5 * (sim_sr / 10.0))
        st.success(f"Score 4.2:  **{sim_sr_m:.2f} / 15.00 Marks**")

    with col2:
        st.markdown("#### 4.3–4.5 Academic Performance Index (Max 30 Marks)")
        s_api1 = st.slider("1st Year API (Max 10)", 0.0, 10.0, float(min(10.0, avg_api1)), 0.01, key="s_api1")
        s_api2 = st.slider("2nd Year API (Max 10)", 0.0, 10.0, float(min(10.0, avg_api2)), 0.01, key="s_api2")
        s_api3 = st.slider("3rd Year API (Max 10)", 0.0, 10.0, float(min(10.0, avg_api3)), 0.01, key="s_api3")
        sim_api_m = s_api1 + s_api2 + s_api3
        st.success(f"Score 4.3–4.5:  **{sim_api_m:.2f} / 30.00 Marks**")

        st.divider()
        st.markdown("#### 4.6 Placement & Higher Studies (Max 30 Marks)")
        sim_p = st.slider("Placement Index P (%)", 0.0, 100.0, 85.0, 0.1, key="sim_p")
        sim_p_m = min(30.0, 0.3 * sim_p)
        st.success(f"Score 4.6:  **{sim_p_m:.2f} / 30.00 Marks**")

    st.divider()
    sim_total = sim_er_m + sim_sr_m + sim_api_m + sim_p_m
    st.markdown(f"### Simulated Criterion 4 Score: **{sim_total:.2f} / 95.00 Marks** (Excl. 4.7 Professional Activities)")

# ── TAB 5: Upload Result Sheets ───────────────────────────────────────────────
with tab_upload:
    st.subheader("📤 Upload Semester Result Sheets or Batch Archives")
    st.markdown("""
    Upload raw examination result sheets to automatically extract student marks, evaluate APIs, and update all NBA Criterion 4 tables live.
    
    * **Single or Multiple Excel Files**: `.xlsx`, `.xls` (e.g. `UG_I_SEM.xlsx`, `UG_II_SEM.xlsx`, etc.)
    * **PDF Reports**: `.pdf` grade summary sheets
    * **ZIP Archive**: A `.zip` archive containing one or all 5 `RESULT_SHEETS_*` folders
    """)

    main_files = st.file_uploader(
        "Choose semester sheets or a ZIP archive to upload:",
        type=["xlsx", "xls", "pdf", "zip"],
        accept_multiple_files=True,
        key="main_file_uploader",
        help="Upload 1 sheet, multiple sheets, or a zip containing batch folders."
    )

    if main_files:
        st.write(f"📁 Selected **{len(main_files)} file(s)** ready for processing.")
        if st.button("🚀 Process & Save Uploaded Sheets", type="primary", key="btn_main_upload"):
            with st.spinner("Processing and parsing uploaded sheets..."):
                total_saved = 0
                all_paths = []
                for uf in main_files:
                    count, paths = save_uploaded_file(uf, base_dir=PROJECT_ROOT)
                    total_saved += count
                    all_paths.extend(paths)

                st.cache_data.clear()
                st.success(f"🎉 Successfully processed and saved **{total_saved} file(s)** into local batch folders!")
                with st.expander("View Saved Files", expanded=False):
                    for p in all_paths:
                        st.write(f"- `{os.path.relpath(p, PROJECT_ROOT)}`")
                st.info("The dashboard has automatically reloaded with the new student records.")
                st.rerun()

# ── TAB 6: ML Insights (analytical layer, independent of the NBA tables) ──────
# Read-only view of outputs from `python -m src.ml.train_models all`. Isolated in
# try/except so the ML layer can never break the official NBA tabs above.
with tab_ml:
    try:
        from dashboard.ml_insights import render as render_ml_insights
        render_ml_insights(PROJECT_ROOT)
    except Exception as _ml_err:
        st.error(f"ML Insights could not be loaded: {_ml_err}")
