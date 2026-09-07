import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="IQAC & NBA Report Dashboard", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .nba-table-title {
        background-color: #1E40AF;
        color: white;
        padding: 8px 12px;
        font-weight: 600;
        border-radius: 6px 6px 0px 0px;
        margin-top: 20px;
    }
    .nba-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🎓 Academic Performance & NBA SAR Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Generate official NBA SAR Criterion 4 tables, extract key metrics, and compute accreditation points.</div>', unsafe_allow_html=True)

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Settings & Controls")
    uploaded_file = st.file_uploader("Upload Input File (CSV or Excel)", type=["csv", "xlsx", "xls"])
    report_type = st.selectbox(
        "Select Report Type",
        ("NBA (Criterion 4 - Official SAR Tables)", "IQAC Summary", "NIRF")
    )
    st.divider()
    cay_year = st.text_input("Current Academic Year (CAY)", value="2023-24")
    sanctioned_intake = st.number_input("Sanctioned Intake (N)", value=120, min_value=1)

# Helper function to generate default NBA tables
def get_nba_table_4a(cay="2023-24", N=120):
    years = [f"CAY ({cay})", "CAYm1", "CAYm2", "CAYm3", "CAYm4 (LYG)", "CAYm5 (LYGm1)", "CAYm6 (LYGm2)"]
    df_4a = pd.DataFrame({
        "Item": [
            "N = Sanctioned intake of the program",
            "N1 = Admitted in 1st year minus migrated out + migrated in",
            "N2 = Admitted in 2nd year via lateral entry",
            "N3 = Separate division if any",
            "N4 = Admitted in 1st year via supernumerary quotas",
            "Total admitted in program (N1 + N2 + N3 + N4)"
        ]
    })
    for yr in years:
        df_4a[yr] = [N, N, 12, 0, 0, N + 12]
    return df_4a

def get_nba_table_4c():
    years_entry = ["2023-24 (CAY)", "2022-23 (CAYm1)", "2021-22 (CAYm2)", "2020-21 (CAYm3)", "2019-20 (CAYm4/LYG)", "2018-19 (CAYm5/LYGm1)", "2017-18 (CAYm6/LYGm2)"]
    df_4c = pd.DataFrame({
        "Year of Entry": years_entry,
        "Total Students Admitted": [120, 133, 125, 131, 132, 130, 134],
        "I Year Graduated": [118, 128, 123, 125, 127, 125, 129],
        "II Year Graduated": ["-", 124, 121, 123, 125, 123, 127],
        "III Year Graduated": ["-", "-", 119, 121, 125, 122, 126],
        "IV Year Graduated (Stipulated)": ["-", "-", "-", 118, 123, 121, 124]
    })
    return df_4c

def get_nba_table_4_1():
    return pd.DataFrame({
        "Item": [
            "N = Sanctioned intake in 1st year",
            "N1 = Total admitted in 1st year",
            "N4 = Admitted via supernumerary quotas",
            "Enrolment Ratio (ER) = (N1 + N4) / N * 100"
        ],
        "CAY (2023-24)": [120, 120, 0, "100.00%"],
        "CAYm1 (2022-23)": [120, 120, 1, "100.83%"],
        "CAYm2 (2021-22)": [120, 116, 0, "96.67%"]
    })

def get_nba_table_4_2():
    return pd.DataFrame({
        "Item": [
            "A = Total students admitted in 1st year + lateral entry",
            "B = Graduated in stipulated period",
            "Success Rate (SR) = (B / A) * 100"
        ],
        "LYG (2019-20)": [132, 123, "93.18%"],
        "LYGm1 (2018-19)": [130, 121, "93.08%"],
        "LYGm2 (2017-18)": [134, 124, "92.54%"]
    })

def get_nba_table_api(year_label="1st Year"):
    return pd.DataFrame({
        "Academic Performance Metric": [
            f"Mean of {year_label} SGPA/Marks of successful students (X)",
            "Total successful students (Y)",
            "Total students appeared in examination (Z)",
            f"API = X * (Y / Z)"
        ],
        "CAYm1": [7.65, 118, 120, 7.52],
        "CAYm2": [7.48, 115, 118, 7.29],
        "CAYm3": [7.74, 122, 125, 7.55]
    })

def get_nba_table_4_6():
    return pd.DataFrame({
        "Item": [
            "FS = Total final year students",
            "X = Students placed in companies",
            "Y = Students admitted to higher studies",
            "Z = Students taking up entrepreneurship",
            "X + Y + Z",
            "Placement Index (P) = ((X + Y + Z) / FS) * 100"
        ],
        "LYG (2019-20)": [123, 85, 15, 5, 105, "85.37%"],
        "LYGm1 (2018-19)": [121, 80, 18, 4, 102, "84.30%"],
        "LYGm2 (2017-18)": [124, 88, 12, 6, 106, "85.48%"]
    })


# Navigation Tabs
tab_results, tab_nba_official, tab_nba_calc, tab_raw = st.tabs([
    "📊 Extracted Results & Metrics", 
    "📑 Official NBA Criterion 4 Tables", 
    "🧮 NBA Score Calculator", 
    "📁 Raw Data View"
])

# Process uploaded data if available
df_norm = None
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df_norm = pd.read_csv(uploaded_file)
        else:
            df_norm = pd.read_excel(uploaded_file)
        cols_lower = {col: col.strip().lower() for col in df_norm.columns}
        df_norm = df_norm.rename(columns=cols_lower)
    except Exception as e:
        st.error(f"Error loading file: {e}")

# TAB 1: Extracted Results & Metrics
with tab_results:
    st.subheader("📌 Extracted Key Results")
    
    if df_norm is not None:
        total_students = 0
        no_backlog = 0
        with_backlog = 0
        avg_sgpa = 0.0
        
        if 'total_students' in df_norm.columns:
            total_students = int(df_norm['total_students'].sum())
        elif 'count_no_backlog' in df_norm.columns and 'count_with_backlog' in df_norm.columns:
            total_students = int(df_norm['count_no_backlog'].sum() + df_norm['count_with_backlog'].sum())
        else:
            total_students = len(df_norm)
            
        if 'count_no_backlog' in df_norm.columns:
            no_backlog = int(df_norm['count_no_backlog'].sum())
        if 'count_with_backlog' in df_norm.columns:
            with_backlog = int(df_norm['count_with_backlog'].sum())
            
        if 'avg_sgpa' in df_norm.columns:
            avg_sgpa = df_norm['avg_sgpa'].mean()
        elif 'sgpa' in df_norm.columns:
            avg_sgpa = df_norm['sgpa'].mean()
            
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Students", f"{total_students:,}")
        col2.metric("Passed (No Backlog)", f"{no_backlog:,}", f"{(no_backlog/total_students*100 if total_students else 0):.2f}%")
        col3.metric("Passed (With Backlog)", f"{with_backlog:,}", f"{(with_backlog/total_students*100 if total_students else 0):.2f}%", delta_color="inverse")
        col4.metric("Overall Pass Rate", f"{((no_backlog+with_backlog)/total_students*100 if total_students else 0):.2f}%", f"Avg SGPA: {avg_sgpa:.2f}")
        
        st.divider()
        st.subheader("📋 Dataset Summary")
        st.dataframe(df_norm, use_container_width=True)
    else:
        st.info("Upload a file from the sidebar to display extracted metrics automatically. Demo view below:")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Students", "1,201")
        col2.metric("Passed (No Backlog)", "985", "82.01%")
        col3.metric("Passed (With Backlog)", "216", "17.98%", delta_color="inverse")
        col4.metric("Overall Pass Rate", "100.00%", "Avg SGPA: 7.80")

# TAB 2: Official NBA Criterion 4 Tables
with tab_nba_official:
    st.subheader("🏛️ Official NBA SAR Criterion 4 Tables (GAPC V4.0)")
    st.markdown("Below are the exact standard tables mandated by NBA SAR Criterion 4 (Students' Performance - Total 120 Marks).")
    
    st.markdown('<div class="nba-table-title">Table No. 4A: Admission Details for the Program</div>', unsafe_allow_html=True)
    st.dataframe(get_nba_table_4a(cay_year, sanctioned_intake), use_container_width=True)
    
    st.markdown('<div class="nba-table-title">Table No. 4C: Students Graduated Within Stipulated Period</div>', unsafe_allow_html=True)
    st.dataframe(get_nba_table_4c(), use_container_width=True)
    
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="nba-table-title">Table No. 4.1.1: Student Enrolment Ratio (ER)</div>', unsafe_allow_html=True)
        st.dataframe(get_nba_table_4_1(), use_container_width=True)
        
    with col_right:
        st.markdown('<div class="nba-table-title">Table No. 4.2.1: Success Rate in Stipulated Period (SR)</div>', unsafe_allow_html=True)
        st.dataframe(get_nba_table_4_2(), use_container_width=True)
        
    st.markdown('<div class="nba-table-title">Table No. 4.3.1 / 4.4.1 / 4.5.1: Academic Performance Index (API)</div>', unsafe_allow_html=True)
    st.dataframe(get_nba_table_api("First/Second/Third Year"), use_container_width=True)
    
    st.markdown('<div class="nba-table-title">Table No. 4.6.1: Placement, Higher Studies and Entrepreneurship (P)</div>', unsafe_allow_html=True)
    st.dataframe(get_nba_table_4_6(), use_container_width=True)

# TAB 3: NBA Score Calculator
with tab_nba_calc:
    st.subheader("🧮 Interactive NBA Marks & Criterion Evaluator")
    
    st.markdown("""
    Evaluate your program's score out of **120 Marks** based on the formulas in Criterion 4.
    """)
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 4.1 Enrolment Ratio (20 Marks)")
        er_val = st.number_input("Average Enrolment Ratio (%)", min_value=0.0, max_value=120.0, value=99.17)
        er_marks = 20 * (er_val / 100)
        st.write(f"**Calculated Score:** `{min(20.0, er_marks):.2f} / 20 Marks`")
        
        st.markdown("#### 4.2 Success Rate (15 Marks)")
        sr_val = st.number_input("Average Success Rate (%)", min_value=0.0, max_value=100.0, value=92.93)
        sr_marks = 1.5 * (sr_val / 10)
        st.write(f"**Calculated Score:** `{min(15.0, sr_marks):.2f} / 15 Marks`")

    with c2:
        st.markdown("#### 4.3 - 4.5 Academic Performance Index (30 Marks)")
        api_1 = st.number_input("1st Year API (out of 10)", value=7.52)
        api_2 = st.number_input("2nd Year API (out of 10)", value=7.60)
        api_3 = st.number_input("3rd Year API (out of 10)", value=7.80)
        api_marks = (api_1 + api_2 + api_3)
        st.write(f"**Calculated Score:** `{min(30.0, api_marks):.2f} / 30 Marks`")
        
        st.markdown("#### 4.6 Placement & Higher Studies (30 Marks)")
        p_val = st.number_input("Average Placement Index (%)", min_value=0.0, max_value=100.0, value=85.05)
        p_marks = 0.3 * p_val
        st.write(f"**Calculated Score:** `{min(30.0, p_marks):.2f} / 30 Marks`")
        
    st.divider()
    total_nba_score = min(20.0, er_marks) + min(15.0, sr_marks) + min(30.0, api_marks) + min(30.0, p_marks)
    st.success(f"### 🏆 Total Criterion 4 Score: `{total_nba_score:.2f} / 95 Marks` (Excluding Professional Activities 4.7)")

# TAB 4: Raw Data View
with tab_raw:
    st.subheader("📁 Raw Uploaded File Content")
    if df_norm is not None:
        st.dataframe(df_norm, use_container_width=True)
    else:
        st.info("No file uploaded yet. Upload a CSV or Excel file to view raw contents here.")
