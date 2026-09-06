# Data Validation Report: 21-25 Batch

- **Total Unique Students**: 145
- **Regular Students (Complete)**: 139
- **Diploma Students (Complete)**: 1
- **Unknown/Inconsistent Students**: 5
- **Semester Records**: 1140
- **TAL Records**: 16
- **Unknown Result_Status records**: 178

## Inconsistent Students
- 5 students have inconsistent/incomplete semester histories.

## Anomalies / Edge Cases
- TAL records are preserved and mapped to `Result_Status = 'TAL'`. They are NOT counted as backlog.
- Unknown Result_Status records (such as missing/blank NOBL) do not trigger a backlog classification. They remain strictly `Unknown`.
