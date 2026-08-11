---
id: TASK-26
title: Prevent duplicate Synthesia2MIDI instances
status: In Progress
assignee: []
created_date: '2026-08-11 19:02'
labels:
  - startup
  - packaging
  - reliability
dependencies: []
modified_files:
  - synthesia2midi/run.py
  - synthesia2midi/synthesia2midi/single_instance.py
  - tests/test_single_instance.py
  - backlog/tasks
priority: high
type: bug
ordinal: 26000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add a fast single-instance guard at the packaged GUI entrypoint so repeated launch commands cannot create many Qt application processes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The first launch acquires a per-user process lock before logging, Qt, or application imports.
- [ ] #2 Concurrent duplicate launches exit successfully without creating another app window or run log.
- [ ] #3 The lock is released automatically on normal exit and operating-system process cleanup, allowing later launches.
- [ ] #4 The behavior works in source and packaged entrypoints on Windows and remains portable on macOS/Linux.
- [ ] #5 Regression tests exercise real cross-process lock contention and entrypoint ordering.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Add failing cross-process tests, implement a standard-library lock guard, wire it before heavy startup imports, then run focused and default verification gates.
<!-- SECTION:PLAN:END -->
