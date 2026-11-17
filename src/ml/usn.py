"""
usn.py - USN parsing.

Format: 1MS<YY><BR><NNN>[-<suffix>]
  * YY      admission year of the USN
  * NNN>=400 lateral (diploma) entry, admitted into the 2nd year of the batch
             that started one year earlier (batch cohort = YY - 1)
  * suffix  '-T' appears only in a student's first term (Sem I for regular,
            Sem III for lateral) and the same base USN appears without it in
            later terms, so students are linked on the base USN. The raw value
            is retained for traceability.
"""

import re
from typing import Dict, Optional

from src.ml.config import LATERAL_SERIAL_MIN

# `junk` captures name letters fused into the USN cell by a PDF-to-Excel
# conversion (e.g. '1MS23CS004-TABHIJIT'); such USNs are flagged as contaminated.
USN_RE = re.compile(
    r"^(?P<base>1MS(?P<yy>\d{2})(?P<branch>[A-Z]{2})(?P<serial>\d{3}))(?:-(?P<suffix>T|D)(?P<junk>[A-Z][A-Z .']*)?)?$")


def parse_usn(raw: Optional[str]) -> Optional[Dict[str, object]]:
    if raw is None:
        return None
    t = str(raw).strip().upper()
    m = USN_RE.match(t)
    if not m:
        return None
    yy = m.group("yy")
    serial = int(m.group("serial"))
    lateral = serial >= LATERAL_SERIAL_MIN
    batch = int(yy) - 1 if lateral else int(yy)
    return {
        "usn_raw": t,
        "usn": m.group("base"),
        "usn_suffix": m.group("suffix"),
        "usn_year": yy,
        "branch": m.group("branch"),
        "serial": serial,
        "entry_type": "Lateral" if lateral else "Regular",
        "batch_cohort": f"{batch:02d}",
        "usn_contaminated": m.group("junk") is not None,
    }


def is_usn(token: Optional[str]) -> bool:
    return parse_usn(token) is not None
