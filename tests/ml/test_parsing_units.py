"""Unit tests: grade classification, USN parsing, course-code parsing."""

from src.ml.course_codes import is_code_like, parse_course_code, parse_ltps
from src.ml.grades import classify_grade, outcome_for_class, scale_grade_point
from src.ml.usn import parse_usn


# ---------------------------------------------------------------- grades

def test_verified_grades_map_to_outcomes():
    assert classify_grade("A+") == "graded_pass"
    assert classify_grade("P") == "graded_pass"
    assert classify_grade("F") == "graded_fail"
    assert classify_grade("Pass") == "nongraded_pass"
    assert classify_grade("Fail") == "nongraded_fail"
    assert outcome_for_class(classify_grade("NE")) == "not_eligible"
    assert outcome_for_class(classify_grade("AB")) == "absent"
    assert outcome_for_class(classify_grade("TAL")) == "pending"


def test_unverified_codes_are_never_pass_or_fail():
    for code in ["DX", "PP", "X", "I", "S", "W", "D", "E", "ZZ"]:
        assert outcome_for_class(classify_grade(code)) == "unknown", code


def test_empty_cell_is_not_a_grade():
    assert classify_grade(None) is None
    assert classify_grade("   ") is None


def test_scale_points():
    assert scale_grade_point("O") == 10
    assert scale_grade_point("P") == 4
    assert scale_grade_point("F") == 0
    assert scale_grade_point("DX") is None


# ---------------------------------------------------------------- USN

def test_regular_usn():
    p = parse_usn("1MS21CS045")
    assert p["usn"] == "1MS21CS045" and p["entry_type"] == "Regular" and p["batch_cohort"] == "21"
    assert p["usn_contaminated"] is False


def test_lateral_usn_joins_previous_batch():
    p = parse_usn("1MS25CS420")
    assert p["entry_type"] == "Lateral" and p["batch_cohort"] == "24"


def test_provisional_suffix_links_to_base_usn():
    p = parse_usn("1MS23CS198-T")
    assert p["usn"] == "1MS23CS198" and p["usn_suffix"] == "T"


def test_name_fused_into_usn_cell_is_flagged():
    p = parse_usn("1MS23CS004-TABHIJIT")
    assert p["usn"] == "1MS23CS004" and p["usn_contaminated"] is True


def test_non_usn_rejected():
    assert parse_usn("Sl No.") is None
    assert parse_usn("1MS21C001") is None


# ---------------------------------------------------------------- course codes

def test_course_code_variants():
    assert parse_course_code("24CS31")["base_code"] == "CS31"
    assert parse_course_code("24CS31")["scheme_year"] == "24"
    p = parse_course_code("CS31(OO)")
    assert p["base_code"] == "CS31" and p["variant_tag"] == "OO" and p["scheme_year"] is None
    assert parse_course_code("CS44(21)")["scheme_year"] == "21"
    assert parse_course_code("EIOE01(N)")["variant_tag"] == "N"
    assert parse_course_code("HS391K")["base_code"] == "HS391K"


def test_code_like_excludes_labels():
    assert is_code_like("CS32") and is_code_like("24UHV38") and is_code_like("MBAAEC313")
    assert not is_code_like("USN") and not is_code_like("GR") and not is_code_like("Data")


def test_ltps_credits():
    assert parse_ltps("3:0:1:0")["credits"] == 4
    assert parse_ltps("0:0:0:0")["credits"] == 0
    assert parse_ltps("Digital") is None
