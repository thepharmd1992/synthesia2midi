---
id: TASK-26
title: Prevent duplicate Synthesia2MIDI instances
status: Done
assignee: []
created_date: '2026-08-11 19:02'
updated_date: '2026-08-11 19:18'
labels:
  - startup
  - packaging
  - reliability
dependencies: []
modified_files:
  - ARCHITECTURE.MD
  - backlog/tasks/task-26 - Prevent-duplicate-Synthesia2MIDI-instances.md
  - synthesia2midi/run.py
  - synthesia2midi/synthesia2midi/single_instance.py
  - tests/test_packaged_entrypoint.py
  - tests/test_single_instance.py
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
- [x] #1 The first launch acquires a per-user process lock before logging, Qt, or application imports.
- [x] #2 Concurrent duplicate launches exit successfully without creating another app window or run log.
- [x] #3 The lock is released automatically on normal exit and operating-system process cleanup, allowing later launches.
- [x] #4 The behavior works in source and packaged entrypoints on Windows and remains portable on macOS/Linux.
- [x] #5 Regression tests exercise real cross-process lock contention and entrypoint ordering.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Add failing cross-process tests, implement a standard-library lock guard, wire it before heavy startup imports, then run focused and default verification gates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented a dependency-free per-user OS file lock before runtime paths, logging, Qt, and application imports. Duplicate launches exit with status 0; Windows uses msvcrt byte-range locking and macOS/Linux use flock. The OS releases the lock on normal or forced exit. Verification: 20 focused tests passed; 565 applicable full-suite tests passed with one unrelated environment-specific test deselected; clean Windows portable build and smoke test passed; 30 concurrent packaged launches produced zero nonzero launcher exits, one app process, and one new run log.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added and packaged an early single-instance guard so launch storms cannot create multiple Synthesia2MIDI GUI processes. Covered contention, exit recovery, entrypoint order, pre-logging duplicate exit, and a 30-launch packaged stress test.
<!-- SECTION:FINAL_SUMMARY:END -->
