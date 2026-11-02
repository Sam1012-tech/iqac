"""
main.py - NBA SAR Criterion 4 Automation Pipeline (Tier-I GAPC V4.0).

Discovers batch folders (RESULT_SHEETS_21_to_25/, RESULT_SHEETS_22_to_26/, etc.),
parses MSRIT semester grade sheets, evaluates academic performance indices (API),
calculates admission & success rate tables (4A, 4B, 4C, 4.1.1, 4.2.1, 4.3.1, 4.4.1, 4.5.1),
prints console tables, and exports reports/NBA_Criterion_4_Final_Tables.xlsx.
"""

import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import openpyxl
import pandas as pd

from src.parser import scan_all_batch_folders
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


def print_banner(title: str, width: int = 80):
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)


def print_table_box(title: str, df: pd.DataFrame):
    print("\n" + "-" * 80)
    print(f"  {title}")
    print("-" * 80)
    print(df.to_string(index=False))


def run_pipeline(base_dir: str = ".", output_excel: str = "reports/NBA_Criterion_4_Final_Tables.xlsx", cay_year: str = "2023-24"):
    print_banner(f"NBA SAR CRITERION 4 AUTOMATION PIPELINE (TIER-I GAPC V4.0) | CAY: {cay_year}")

    # 1. Load Administrative Admissions Data
    config_file = os.path.join(base_dir, "data", "admissions.json")
    print(f"[1/5] Loading administrative admissions config from: {config_file}")
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Admissions config file not found: {config_file}")
    adm_data = load_admissions_config(config_file)
    sanctioned_n = adm_data.get("sanctioned_intake_N", 120)
    print(f"      Sanctioned Intake (N): {sanctioned_n}")
    print(f"      Assessment Batches Defined: {list(adm_data.get('admissions', {}).keys())}")

    # 2. Discover and Parse Semester Result Sheets
    print(f"\n[2/5] Scanning and parsing batch folders across: {base_dir}")
    batch_results = scan_all_batch_folders(base_dir)
    total_files = sum(len(sems) for sems in batch_results.values())
    print(f"      Discovered {len(batch_results)} cohorts with {total_files} semester result sheets:")
    for cohort in sorted(batch_results.keys()):
        sems = sorted(batch_results[cohort].keys())
        print(f"        * Cohort '{cohort}' (20{cohort} entry): Semesters {sems}")

    # 3. Compute NBA SAR Criterion 4 Tables
    print(f"\n[3/5] Computing official SAR Criterion 4 Tables (4A through 4.5.1) for CAY={cay_year}...")
    
    # Table 4A: Admission details (excluding multiple entry/exit)
    t4a_df = compute_table_4a(adm_data, cay_year=cay_year)
    
    # Table 4B: Multiple entry/exit points
    t4b_df = compute_table_4b(adm_data, cay_year=cay_year)
    
    # Table 4C: Stipulated period graduation
    t4c_df = compute_table_4c(adm_data, cay_year=cay_year)
    
    # Table 4.1.1: Enrolment Ratio
    t4_1_df, avg_er, er_pts = compute_table_4_1_1(adm_data, cay_year=cay_year)
    
    # Table 4.2.1: Success Rate in Stipulated Period
    t4_2_df, avg_sr, sr_pts = compute_table_4_2_1(adm_data, cay_year=cay_year)
    
    # Table 4.3.1: Academic Performance 1st Year (API)
    t4_3_df, avg_api1, api1_marks = compute_table_4_3_1(batch_results, adm_data, cay_year=cay_year)
    
    # Table 4.4.1: Academic Performance 2nd Year (API)
    t4_4_df, avg_api2, api2_marks = compute_table_4_4_1(batch_results, adm_data, cay_year=cay_year)
    
    # Table 4.5.1: Academic Performance 3rd Year (API)
    t4_5_df, avg_api3, api3_marks = compute_table_4_5_1(batch_results, adm_data, cay_year=cay_year)
    
    # Criterion 4 Summary Scorecard
    summary_df = compute_criterion_4_summary(er_pts, sr_pts, api1_marks, api2_marks, api3_marks)

    # 4. Print Formatted Console Tables
    print_table_box("TABLE 4A: Admission Details for Program (Excluding Multiple Entry/Exit)", t4a_df)
    print_table_box("TABLE 4B: Admission Details for Program Through Multiple Entry/Exit", t4b_df)
    print_table_box("TABLE 4C: Number of Students Graduated Within Stipulated Period", t4c_df)
    print_table_box(f"TABLE 4.1.1: Student Enrolment Ratio in 1st Year (Avg ER: {avg_er:.2f}%, Marks: {er_pts:.2f}/20)", t4_1_df)
    print_table_box(f"TABLE 4.2.1: Success Rate in Stipulated Period (Avg SR: {avg_sr:.2f}%, Marks: {sr_pts:.2f}/15)", t4_2_df)
    print_table_box(f"TABLE 4.3.1: Academic Performance of 1st-Year Students (Avg API: {avg_api1:.4f}, Marks: {api1_marks:.2f}/10)", t4_3_df)
    print_table_box(f"TABLE 4.4.1: Academic Performance of 2nd-Year Students (Avg API: {avg_api2:.4f}, Marks: {api2_marks:.2f}/10)", t4_4_df)
    print_table_box(f"TABLE 4.5.1: Academic Performance of 3rd-Year Students (Avg API: {avg_api3:.4f}, Marks: {api3_marks:.2f}/10)", t4_5_df)
    print_table_box("CRITERION 4 SUMMARY SCORECARD (Sections 4.1 to 4.5.1)", summary_df)

    # 5. Export to Formatted Excel Workbook
    print(f"\n[4/5] Exporting formatted Excel workbook to: {output_excel}")
    export_criterion_4_excel(
        output_path=output_excel,
        table_4a=t4a_df,
        table_4b=t4b_df,
        table_4c=t4c_df,
        table_4_1_1=t4_1_df,
        avg_er=avg_er,
        er_points=er_pts,
        table_4_2_1=t4_2_df,
        avg_sr=avg_sr,
        sr_points=sr_pts,
        table_4_3_1=t4_3_df,
        avg_api1=avg_api1,
        api1_marks=api1_marks,
        table_4_4_1=t4_4_df,
        avg_api2=avg_api2,
        api2_marks=api2_marks,
        table_4_5_1=t4_5_df,
        avg_api3=avg_api3,
        api3_marks=api3_marks,
        summary_df=summary_df
    )

    # 6. Verify Assertions
    print("\n[5/5] Running verification assertions...")
    assert os.path.exists(output_excel), f"Output Excel file {output_excel} does not exist!"
    excel_size = os.path.getsize(output_excel)
    assert excel_size > 5000, f"Output Excel file is unexpectedly small: {excel_size} bytes"

    # Validate Workbook Sheets
    wb = openpyxl.load_workbook(output_excel, read_only=True)
    sheet_names = wb.sheetnames
    wb.close()
    
    expected_sheets = [
        "Table 4A", "Table 4B", "Table 4C",
        "Table 4.1.1", "Table 4.2.1", "Table 4.3.1",
        "Table 4.4.1", "Table 4.5.1", "Criterion 4 Summary"
    ]
    for es in expected_sheets:
        assert es in sheet_names, f"Expected sheet '{es}' missing from Excel report! Found: {sheet_names}"

    # Quantitative Assertions
    assert avg_er >= 90.0, f"Average ER should be >= 90%, got {avg_er}"
    assert er_pts == 20.0, f"ER points should be 20.0, got {er_pts}"
    assert avg_sr >= 90.0, f"Average SR should be >= 90%, got {avg_sr}"
    assert sr_pts >= 13.0, f"SR points should be >= 13.0, got {sr_pts}"

    # API Assertions
    assert avg_api1 > 7.0, f"1st Year API should be > 7.0, got {avg_api1}"
    assert avg_api2 > 7.0, f"2nd Year API should be > 7.0, got {avg_api2}"
    assert avg_api3 > 7.0, f"3rd Year API should be > 7.0, got {avg_api3}"

    total_marks = summary_df.iloc[-1]["Marks Obtained"]
    assert 50.0 <= total_marks <= 65.0, f"Total Criterion 4 marks (4.1 to 4.5.1) should be between 50 and 65, got {total_marks}"

    print(f"      [PASSED] All {len(expected_sheets)} Excel sheets validated verbatim.")
    print(f"      [PASSED] Quantitative metrics: ER={avg_er:.2f}%, SR={avg_sr:.2f}%, API1={avg_api1:.4f}, API2={avg_api2:.4f}, API3={avg_api3:.4f}")
    print(f"      [PASSED] Criterion 4 Score (up to 4.5.1): {total_marks:.2f} / 65.00 Marks.")
    print_banner("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NBA SAR Criterion 4 Calculation & Export Engine")
    parser.add_argument("--cay", default="2023-24", help="Current Academic Year (e.g. 2023-24, 2024-25)")
    parser.add_argument("--output", default="reports/NBA_Criterion_4_Final_Tables.xlsx", help="Output Excel path")
    args = parser.parse_args()
    run_pipeline(output_excel=args.output, cay_year=args.cay)
