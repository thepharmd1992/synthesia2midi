---
id: TASK-29
title: Bound lit-key calibration and retain full discovery
status: In Progress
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
- [ ] Default app scan stops after two complete reliable color families.
- [ ] Quick search is bounded; partial/empty review offers Full Scan.
- [ ] Full discovery, saved identities, and cancel/keep/retry behavior remain covered.
- [ ] Translations, visual check, work comparison, and required tests pass.

## Plan
See [plan](../../specs/002-quick-lit-scan/plan.md) and [tasks](../../specs/002-quick-lit-scan/tasks.md).
