"""
inventory.py - Discover result-sheet files, hash them and detect duplicates.

Duplicates are detected by SHA-256 of the file bytes, never by name or size.
For each duplicate group one canonical copy is chosen: the copy whose folder
cohort (RESULT_SHEETS_<YY>_to_..) equals the dominant batch cohort of the
students in the file. The other copies are excluded from the ML dataset.
"""

import glob
import hashlib
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional

from src.ml.config import PROJECT_ROOT, RESULT_SHEETS_GLOB, SUPPORTED_EXTENSIONS

_ROMAN = {"VIII": 8, "VII": 7, "VI": 6, "IV": 4, "V": 5, "III": 3, "II": 2, "I": 1}


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def semester_from_filename(name: str) -> Optional[int]:
    m = re.search(r"_(VIII|VII|VI|IV|V|III|II|I|\d)_SEM", os.path.basename(name).upper())
    if not m:
        return None
    tok = m.group(1)
    return int(tok) if tok.isdigit() else _ROMAN[tok]


def folder_cohort(folder: str) -> Optional[str]:
    m = re.search(r"RESULT_SHEETS_(\d{2})_to_(\d{2})", os.path.basename(folder), re.IGNORECASE)
    return m.group(1) if m else None


def discover_files(base_dir: str = PROJECT_ROOT) -> List[Dict[str, object]]:
    files: List[Dict[str, object]] = []
    for folder in sorted(glob.glob(os.path.join(base_dir, RESULT_SHEETS_GLOB))):
        if not os.path.isdir(folder):
            continue
        for path in sorted(os.listdir(folder)):
            full = os.path.join(folder, path)
            ext = os.path.splitext(path)[1].lower()
            if not os.path.isfile(full):
                continue
            rel = os.path.relpath(full, base_dir).replace("\\", "/")
            files.append({
                "path": rel,
                "abs_path": full,
                "folder": os.path.basename(folder),
                "folder_cohort": folder_cohort(folder),
                "filename": path,
                "extension": ext,
                "supported": ext in SUPPORTED_EXTENSIONS,
                "size_bytes": os.path.getsize(full),
                "sha256": sha256_of(full),
                "filename_semester": semester_from_filename(path),
            })
    return files


def group_duplicates(files: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for f in files:
        groups[f["sha256"]].append(f)
    return groups
