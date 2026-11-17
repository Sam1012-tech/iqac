"""
course_codes.py - Parse MSRIT course codes.

Observed forms in the result sheets:
    CS31            unprefixed (2021-scheme era sheets)
    24CS31          2-digit scheme-year prefix (later sheets)
    CS31(O) (OO) (OOO) (o)   older-scheme variants offered to repeaters
    CS31(R)         re-registration variant
    CS31(21)        scheme-year given as a tag
    EIOE01(N)       other tags
    HS391K, CSAEC310, MBAAEC313, 19CSIN, CSSE   other shapes

The parser never discards the raw code. `base_code` (prefix and tag removed)
is used only to group attempts of the same student; equivalence of courses
across schemes for curriculum analysis is a separate, documented mapping step.
"""

import re
from typing import Dict, Optional

_CODE_RE = re.compile(
    r"^(?P<prefix>\d{2})?(?P<base>[A-Z][A-Z0-9]*)(?:\((?P<tag>[A-Za-z0-9]{1,4})\))?$"
)
_LTPS_RE = re.compile(r"^(\d{1,2}):(\d{1,2}):(\d{1,2}):(\d{1,2})$")

# Header labels that look code-like but are not course codes.
_NON_CODES = {"USN", "GR", "GP", "SGPA", "CGPA", "NAME", "B.E", "BE"}


def is_code_like(token: str) -> bool:
    """Strict test used to locate the course-code row: code shape and at least one digit,
    or a short all-caps code with a scheme prefix."""
    t = token.strip()
    if not t or t.upper() in _NON_CODES:
        return False
    m = _CODE_RE.match(t)
    if not m:
        return False
    return any(ch.isdigit() for ch in t)


def parse_course_code(raw: Optional[str]) -> Dict[str, Optional[str]]:
    """Split a raw course code into prefix (scheme year), base code and variant tag."""
    out = {"course_code_raw": raw, "scheme_prefix": None, "base_code": None,
           "variant_tag": None, "scheme_year": None, "code_parse_ok": False}
    if raw is None:
        return out
    t = str(raw).strip()
    m = _CODE_RE.match(t)
    if not m:
        out["base_code"] = t.upper() or None
        return out
    prefix, base, tag = m.group("prefix"), m.group("base"), m.group("tag")
    out["scheme_prefix"] = prefix
    out["base_code"] = base.upper()
    out["variant_tag"] = tag.upper() if tag else None
    if prefix:
        out["scheme_year"] = prefix
    elif tag and tag.isdigit() and len(tag) == 2:
        out["scheme_year"] = tag
    out["code_parse_ok"] = True
    return out


def parse_ltps(token: Optional[str]) -> Optional[Dict[str, int]]:
    """Parse an 'L:T:P:S' credit pattern. Credits = L + T + P + S
    (verified against GP = grade point x credits in the validation report)."""
    if token is None:
        return None
    m = _LTPS_RE.match(str(token).strip())
    if not m:
        return None
    l, t, p, s = (int(g) for g in m.groups())
    return {"L": l, "T": t, "P": p, "S": s, "credits": l + t + p + s}


def is_ltps(token: str) -> bool:
    return bool(_LTPS_RE.match(token.strip()))
