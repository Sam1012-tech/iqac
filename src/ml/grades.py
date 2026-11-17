"""
grades.py - Grade-token classification.

Design rule: only codes whose meaning is verified are mapped to an outcome.
Every other code keeps its raw value and is classified as `unknown`
(or `legacy_unverified`) so that nothing is silently treated as a pass or fail.

Verified meanings
-----------------
* O, A+, A, B+, B, C, P - graded pass on the current 10-point scale.
  Grade points (O=10 ... P=4) are cross-checked against the sheet's own GP
  column (GP = grade point x credits) in the validation report.
* F                    - graded fail (GP 0).
* Pass / Fail          - non-graded (audit / mandatory) course outcome.
* NE                   - Not Eligible to take the examination.
* AB                   - Absent.
* TAL                  - "To Be Announced" / result pending
                         (definition from docs/data_dictionary.md).

Unverified
----------
* D, E                 - appear only for students of pre-2021 cohorts and carry
                         non-zero GP, consistent with an older grading scale.
                         Kept as `legacy_unverified`.
* DX, PP, X, I, S, W   - meaning not documented in the project; `unknown`.
"""

from typing import Optional

CURRENT_SCALE = {"O": 10, "A+": 9, "A": 8, "B+": 7, "B": 6, "C": 5, "P": 4, "F": 0}

GRADED_PASS = {"O", "A+", "A", "B+", "B", "C", "P"}
GRADED_FAIL = {"F"}
NONGRADED_PASS = {"PASS"}
NONGRADED_FAIL = {"FAIL"}
NOT_ELIGIBLE = {"NE"}
ABSENT = {"AB"}
PENDING = {"TAL"}
LEGACY_UNVERIFIED = {"D", "E"}

# Grade classes (fine-grained) and outcomes (coarse, used later for targets).
CLASS_TO_OUTCOME = {
    "graded_pass": "pass",
    "graded_fail": "fail",
    "nongraded_pass": "pass",
    "nongraded_fail": "fail",
    "not_eligible": "not_eligible",
    "absent": "absent",
    "pending": "pending",
    "legacy_unverified": "unknown",
    "unknown": "unknown",
}


def normalize_grade(token: Optional[str]) -> Optional[str]:
    """Strip whitespace; return None for empty cells. Case is preserved for raw storage."""
    if token is None:
        return None
    t = str(token).strip()
    return t or None


def classify_grade(token: Optional[str]) -> Optional[str]:
    """Return the grade class for a raw grade token, or None for an empty cell."""
    t = normalize_grade(token)
    if t is None:
        return None
    u = t.upper()
    if u in GRADED_PASS:
        return "graded_pass"
    if u in GRADED_FAIL:
        return "graded_fail"
    if u in NONGRADED_PASS:
        return "nongraded_pass"
    if u in NONGRADED_FAIL:
        return "nongraded_fail"
    if u in NOT_ELIGIBLE:
        return "not_eligible"
    if u in ABSENT:
        return "absent"
    if u in PENDING:
        return "pending"
    if u in LEGACY_UNVERIFIED:
        return "legacy_unverified"
    return "unknown"


def outcome_for_class(grade_class: Optional[str]) -> Optional[str]:
    if grade_class is None:
        return None
    return CLASS_TO_OUTCOME[grade_class]


def scale_grade_point(token: Optional[str]) -> Optional[int]:
    """Grade point on the current 10-point scale; None for codes outside that scale."""
    t = normalize_grade(token)
    if t is None:
        return None
    return CURRENT_SCALE.get(t.upper())


def looks_like_grade(token: Optional[str]) -> bool:
    """True if the token is any grade/status code seen in result sheets (verified or not)."""
    t = normalize_grade(token)
    if t is None:
        return False
    u = t.upper()
    known = (GRADED_PASS | GRADED_FAIL | NONGRADED_PASS | NONGRADED_FAIL | NOT_ELIGIBLE
             | ABSENT | PENDING | LEGACY_UNVERIFIED | {"DX", "PP", "X", "I", "S", "W"})
    return u in known
