---
id: TASK-29
title: Bound lit-key calibration and retain full discovery
status: Done
assignee: []
created_date: '2026-09-08 20:00'
labels: [calibration, performance]
dependencies: []
priority: high
---

## Description
Implement the approved [quick-scan specification](../../specs/002-quick-lit-scan/spec.md).
Owner: backend and GUI integration. Preserve the existing uncommitted TASK-27/28 path fixes.

## Acceptance Criteria
- [x] Default app scan stops after two complete reliable color families.
- [x] Quick search is bounded; partial/empty review offers Full Scan.
- [x] Full discovery, saved identities, and cancel/keep/retry behavior remain covered.
- [x] Translations, visual check, work comparison, and required tests pass.

## Plan
See [plan](../../specs/002-quick-lit-scan/plan.md) and [tasks](../../specs/002-quick-lit-scan/tasks.md).

## Verification and handoff
- Scanner regressions: 58 passed; controller/dialog/scanner set: 81 passed.
- Bugfix/localization/audit set: 66 passed. Six production translation catalogs compiled.
- Full Python suite: 617 passed, 29 existing Qt deprecation warnings; compileall and diff checks passed.
- Rendered English, Russian, and pseudo-locale review; inspected English/Russian captures with actual Segoe UI at 14pt. Controls and wrapped explanations fit.
- Deterministic 18,001-frame (10-minute at 30 FPS) two-family fixture: quick 14 discovery samples / 24 frame-provider calls; full 1,801 / 1,811; identical four exemplars. Real-media decoding speed was not benchmarked.
- Reviewed cancellation, timeout partial results, empty review, old four-family behavior, and saved-identity compatibility. Full Scan intentionally reruns from the original baseline.
- Prior TASK-27/28 changes remain untouched and uncommitted. No network tests, generated media commits, or config migration.
