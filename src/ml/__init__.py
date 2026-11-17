"""
src.ml - ML intelligence layer for the IQAC NBA Criterion 4 project.

This package is deliberately independent of the official NBA pipeline
(`src/parser.py`, `src/calculator.py`, `src/exporter.py`). It never imports
from or writes to those modules' outputs. Everything produced here is an
analytical artefact, not an official NBA figure.

Phase 2 modules (dataset extraction and validation):
    config          - paths and constants
    grades          - grade-token classification (verified vs unknown codes)
    course_codes    - course-code parsing (scheme prefix, base code, variant tag)
    usn             - USN parsing (cohort, entry type, provisional suffix)
    inventory       - source-file discovery, hashing, duplicate detection
    course_extractor- layout-aware extraction from Excel and PDF result sheets
    validation      - reconciliation of course rows against sheet summary blocks
    dataset_builder - orchestration, attempt numbering, quarantine, reports
"""
