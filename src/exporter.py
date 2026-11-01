"""
exporter.py - Formatted Excel Exporter for NBA SAR Criterion 4 Tables.

Exports formatted sheets matching NBA Tables 4A, 4B, 4C, 4.1.1, 4.2.1, 4.3.1, 4.4.1, and 4.5.1
to reports/NBA_Criterion_4_Final_Tables.xlsx with professional styling, official titles,
and notes from NBA SAR Tier-I GAPC V4.0.
"""

import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from typing import Dict, Any, Tuple


# Color Palette (Corporate Accreditation Theme)
NAVY_HEADER = "1E3A8A"        # Deep Navy for main table headers
NAVY_TITLE = "0F275A"         # Very dark navy for titles
ICE_BLUE = "EDF2F7"           # Alternating row fill
ACCENT_BLUE = "D9E2EC"        # Subtotal/Average row fill
ACCENT_GREEN = "E2EFDA"       # Marks row fill
WHITE = "FFFFFF"
GRAY_BORDER = "CBD5E1"
TEXT_DARK = "1A202C"

BORDER_THIN = Border(
    left=Side(style='thin', color=GRAY_BORDER),
    right=Side(style='thin', color=GRAY_BORDER),
    top=Side(style='thin', color=GRAY_BORDER),
    bottom=Side(style='thin', color=GRAY_BORDER)
)

BORDER_DOUBLE_BOTTOM = Border(
    left=Side(style='thin', color=GRAY_BORDER),
    right=Side(style='thin', color=GRAY_BORDER),
    top=Side(style='thin', color=GRAY_BORDER),
    bottom=Side(style='double', color='1E3A8A')
)


def style_worksheet(ws: openpyxl.worksheet.worksheet.Worksheet,
                    title: str,
                    df: pd.DataFrame,
                    footnotes: list[str] = None,
                    summary_rows: list[int] = None):
    """
    Renders a formatted DataFrame into an openpyxl Worksheet with standard NBA styling.
    """
    ws.views.sheetView[0].showGridLines = True

    # 1. Title Banner
    ws.row_dimensions[1].height = 28
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(df.columns))
    title_cell = ws.cell(row=1, column=1, value=title)
    title_cell.font = Font(name="Calibri", size=13, bold=True, color=WHITE)
    title_cell.fill = PatternFill(start_color=NAVY_TITLE, end_color=NAVY_TITLE, fill_type="solid")
    title_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # 2. Table Headers (Row 3)
    ws.row_dimensions[3].height = 26
    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=3, column=col_idx, value=str(col_name))
        cell.font = Font(name="Calibri", size=10, bold=True, color=WHITE)
        cell.fill = PatternFill(start_color=NAVY_HEADER, end_color=NAVY_HEADER, fill_type="solid")
        cell.alignment = Alignment(
            horizontal="left" if col_idx == 1 else "center",
            vertical="center",
            wrap_text=True
        )
        cell.border = BORDER_THIN

    # 3. Data Rows (starting from Row 4)
    start_row = 4
    for r_idx, row in df.iterrows():
        current_row = start_row + r_idx
        ws.row_dimensions[current_row].height = 22
        is_summary_row = (summary_rows and r_idx in summary_rows) or (r_idx == len(df) - 1)

        # Alternating background
        row_bg = ACCENT_BLUE if is_summary_row else (ICE_BLUE if r_idx % 2 == 1 else WHITE)

        for col_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=current_row, column=col_idx, value=val)
            
            # Format and font
            is_bold = is_summary_row or (col_idx == 1 and "Total" in str(val))
            cell.font = Font(name="Calibri", size=10, bold=is_bold, color=TEXT_DARK)
            cell.fill = PatternFill(start_color=row_bg, end_color=row_bg, fill_type="solid")
            cell.border = BORDER_DOUBLE_BOTTOM if is_summary_row else BORDER_THIN

            # Alignment
            if col_idx == 1:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center")

    # 4. Footnotes
    last_row = start_row + len(df)
    if footnotes:
        last_row += 1
        for fn in footnotes:
            last_row += 1
            ws.merge_cells(start_row=last_row, start_column=1, end_row=last_row, end_column=len(df.columns))
            fn_cell = ws.cell(row=last_row, column=1, value=fn)
            fn_cell.font = Font(name="Calibri", size=9, italic=True, color="4A5568")
            fn_cell.alignment = Alignment(horizontal="left", vertical="center")

    # 5. Column Widths
    for col_idx in range(1, len(df.columns) + 1):
        col_letter = get_column_letter(col_idx)
        if col_idx == 1:
            ws.column_dimensions[col_letter].width = 46
        else:
            ws.column_dimensions[col_letter].width = 18


def export_criterion_4_excel(
    output_path: str,
    table_4a: pd.DataFrame,
    table_4b: pd.DataFrame,
    table_4c: pd.DataFrame,
    table_4_1_1: pd.DataFrame,
    avg_er: float,
    er_points: float,
    table_4_2_1: pd.DataFrame,
    avg_sr: float,
    sr_points: float,
    table_4_3_1: pd.DataFrame,
    avg_api1: float,
    api1_marks: float,
    table_4_4_1: pd.DataFrame,
    avg_api2: float,
    api2_marks: float,
    table_4_5_1: pd.DataFrame,
    avg_api3: float,
    api3_marks: float,
    summary_df: pd.DataFrame
):
    """
    Exports all Criterion 4 tables to an Excel workbook with sheets named matching SAR GAPC V4.0.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # 1. Summary Sheet
    ws_sum = wb.create_sheet(title="Criterion 4 Summary")
    style_worksheet(
        ws_sum,
        "NBA SAR Criterion 4: Students' Performance (Sections 4.1 to 4.5.1 Summary)",
        summary_df,
        footnotes=[
            "Criterion 4 Total Weightage: 120 Marks.",
            "Sections 4.1 to 4.5.1 Maximum Marks: 65 Marks (Section 4.6 Placement & 4.7 Professional Activities excluded)."
        ],
        summary_rows=[len(summary_df) - 1]
    )

    # 2. Table 4A
    ws_4a = wb.create_sheet(title="Table 4A")
    style_worksheet(
        ws_4a,
        "Table No. 4A: Admission details for the program excluding those admitted through multiple entry and exit points.",
        table_4a,
        footnotes=[
            "CAY = Current Academic Year (2023-24).",
            "CAYm1 = Current Academic Year Minus 1 = Current Assessment Year (2022-23).",
            "CAYm2 = Current Academic Year Minus 2 = Current Assessment Year Minus 1 (2021-22).",
            "LYG = Last Year Graduate (2019-20).",
            "LYGm1 = Last Year Graduate Minus 1 (2018-19).",
            "LYGm2 = Last Year Graduate Minus 2 (2017-18)."
        ],
        summary_rows=[len(table_4a) - 1]
    )

    # 3. Table 4B
    ws_4b = wb.create_sheet(title="Table 4B")
    style_worksheet(
        ws_4b,
        "Table No. 4B: Admission details for the program through multiple entry and exit points.",
        table_4b,
        footnotes=[
            "N5 = N52 + N53 + N54 (Multiple entry into 2nd, 3rd, and 4th years).",
            "N6 = N61 + N62 + N63 (Multiple exit after 1st, 2nd, and 3rd years)."
        ],
        summary_rows=[3, 7]
    )

    # 4. Table 4C
    ws_4c = wb.create_sheet(title="Table 4C")
    style_worksheet(
        ws_4c,
        "Table No. 4C: No. of students graduated within the stipulated period of the program.",
        table_4c,
        footnotes=[
            "Number of students who have successfully graduated in the stipulated period of study [Total of with Backlogs + without Backlogs]."
        ]
    )

    # 5. Table 4.1.1
    # Add summary rows for Average ER and Points to table 4.1.1
    t4_1_full = table_4_1_1.copy()
    row_avg_er = ["Average ER = (ER_1 + ER_2 + ER_3) / 3", f"{avg_er:.2f}%", f"{avg_er:.2f}%", f"{avg_er:.2f}%"]
    row_pts_er = [f"Assessment Points (Max 20) [Table 4.1.2: >=90% -> 20]", f"{er_points:.2f}", f"{er_points:.2f}", f"{er_points:.2f}"]
    t4_1_full.loc[len(t4_1_full)] = row_avg_er
    t4_1_full.loc[len(t4_1_full)] = row_pts_er

    ws_41 = wb.create_sheet(title="Table 4.1.1")
    style_worksheet(
        ws_41,
        "Table No. 4.1.1: Student enrolment ratio in the 1st year.",
        t4_1_full,
        footnotes=[
            f"Average Enrolment Ratio (ER) over 3 academic years = {avg_er:.2f}%.",
            f"ER Points = {er_points:.2f} / 20 Marks (>= 90% students enrolled -> 20 Marks as per Table 4.1.2)."
        ],
        summary_rows=[len(t4_1_full) - 2, len(t4_1_full) - 1]
    )

    # 6. Table 4.2.1
    t4_2_full = table_4_2_1.copy()
    row_avg_sr = ["Average SR of three batches ((SR_1 + SR_2 + SR_3) / 3)", f"{avg_sr:.2f}%", f"{avg_sr:.2f}%", f"{avg_sr:.2f}%"]
    row_pts_sr = ["Assessment Points (SR Points = 1.5 * Average SR / 10, Max 15)", f"{sr_points:.2f}", f"{sr_points:.2f}", f"{sr_points:.2f}"]
    t4_2_full.loc[len(t4_2_full)] = row_avg_sr
    t4_2_full.loc[len(t4_2_full)] = row_pts_sr

    ws_42 = wb.create_sheet(title="Table 4.2.1")
    style_worksheet(
        ws_42,
        "Table No. 4.2.1: The success rate in the stipulated period of a program.",
        t4_2_full,
        footnotes=[
            f"Average Success Rate (SR) of past three batches = {avg_sr:.2f}%.",
            f"SR Points = 1.5 * Average SR / 10 = {sr_points:.2f} / 15 Marks.",
            "Note *: If value of A is less than (N + N2), then A is taken as (N + N2)."
        ],
        summary_rows=[len(t4_2_full) - 2, len(t4_2_full) - 1]
    )

    # 7. Table 4.3.1
    t4_3_full = table_4_3_1.copy()
    row_avg_api1 = ["Average API = (AP1 + AP2 + AP3) / 3", f"{avg_api1:.4f}", f"{avg_api1:.4f}", f"{avg_api1:.4f}"]
    row_pts_api1 = ["Assessment Marks (Max 10) = Average API", f"{api1_marks:.2f}", f"{api1_marks:.2f}", f"{api1_marks:.2f}"]
    t4_3_full.loc[len(t4_3_full)] = row_avg_api1
    t4_3_full.loc[len(t4_3_full)] = row_pts_api1

    ws_43 = wb.create_sheet(title="Table 4.3.1")
    style_worksheet(
        ws_43,
        "Table No. 4.3.1: Academic Performance of the First-Year Students of the Program.",
        t4_3_full,
        footnotes=[
            "Evaluates Year 1 / Sem II results across CAYm1, CAYm2, and CAYm3.",
            f"Average API = {avg_api1:.4f} | Marks Obtained: {api1_marks:.2f} / 10 Marks.",
            "Successful students are those who have proceeded to the 2nd year (Credits Acquired == Credits Registered and CGPA >= 4.0)."
        ],
        summary_rows=[len(t4_3_full) - 2, len(t4_3_full) - 1]
    )

    # 8. Table 4.4.1
    t4_4_full = table_4_4_1.copy()
    row_avg_api2 = ["Average API = (AP1 + AP2 + AP3) / 3", f"{avg_api2:.4f}", f"{avg_api2:.4f}", f"{avg_api2:.4f}"]
    row_pts_api2 = ["Assessment Marks (Max 10) = Average API", f"{api2_marks:.2f}", f"{api2_marks:.2f}", f"{api2_marks:.2f}"]
    t4_4_full.loc[len(t4_4_full)] = row_avg_api2
    t4_4_full.loc[len(t4_4_full)] = row_pts_api2

    ws_44 = wb.create_sheet(title="Table 4.4.1")
    style_worksheet(
        ws_44,
        "Table No. 4.4.1: Academic Performance of the Second Year Students of the Program.",
        t4_4_full,
        footnotes=[
            "Evaluates Year 2 / Sem IV results across CAYm1, CAYm2, and CAYm3.",
            f"Average API = {avg_api2:.4f} | Marks Obtained: {api2_marks:.2f} / 10 Marks.",
            "Successful students are those who have proceeded to the 3rd year."
        ],
        summary_rows=[len(t4_4_full) - 2, len(t4_4_full) - 1]
    )

    # 9. Table 4.5.1
    t4_5_full = table_4_5_1.copy()
    row_avg_api3 = ["Average API = (AP1 + AP2 + AP3) / 3", f"{avg_api3:.4f}", f"{avg_api3:.4f}", f"{avg_api3:.4f}"]
    row_pts_api3 = ["Assessment Marks (Max 10) = Average API", f"{api3_marks:.2f}", f"{api3_marks:.2f}", f"{api3_marks:.2f}"]
    t4_5_full.loc[len(t4_5_full)] = row_avg_api3
    t4_5_full.loc[len(t4_5_full)] = row_pts_api3

    ws_45 = wb.create_sheet(title="Table 4.5.1")
    style_worksheet(
        ws_45,
        "Table No. 4.5.1: Academic Performance of the Third Year Students of the Program.",
        t4_5_full,
        footnotes=[
            "Evaluates Year 3 / Sem VI results across CAYm1, CAYm2, and CAYm3.",
            f"Average API = {avg_api3:.4f} | Marks Obtained: {api3_marks:.2f} / 10 Marks.",
            "Successful students are those who have proceeded to the 4th year."
        ],
        summary_rows=[len(t4_5_full) - 2, len(t4_5_full) - 1]
    )

    # Save workbook
    wb.save(output_path)
    wb.close()
    print(f"Successfully generated formatted Excel report at: {output_path}")
