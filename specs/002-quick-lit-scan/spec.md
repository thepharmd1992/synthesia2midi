# Feature Specification: Quick lit-key calibration

**Feature Branch**: `codex/002-quick-lit-scan`
**Created**: 2026-09-08
**Status**: Approved
**Input**: Stop after reliable left/right natural and sharp examples; retain full discovery and a bounded initial search.

## User Scenarios & Testing

### User Story 1 - Finish ordinary calibration early (Priority: P1)
As a user of a two-color piano video, I receive four reliable examples without waiting for the remaining song.
**Independent Test**: Repeated natural and sharp examples for both colors appear early in a long synthetic video.
**Acceptance Scenarios**:
1. Given two stable colors and both key types, the default scan finishes after repeated confirmation.
2. Given only transient flashes, the scan does not accept those as reliable examples.

### User Story 2 - Decide what to do with a partial scan (Priority: P2)
As a user whose song lacks an example, I can review found samples or search further.
**Independent Test**: A video lacks one sharp example throughout the initial search.
**Acceptance Scenarios**:
1. After at most 60 seconds of video or approximately 15 seconds processing, the quick scan offers review, full scan, retry, and keep-current actions.
2. With zero samples, Use is disabled and Full Scan remains available.
3. Canceling either scan or closing review restores the pre-scan calibration.

### User Story 3 - Discover more colors (Priority: P2)
As a user with three or four colors, I can explicitly scan the full remaining video.
**Independent Test**: A third color appears after the quick-scan window.
**Acceptance Scenarios**:
1. Full Scan searches from the same baseline to the video end, retaining the existing four-family confirmation rule.
2. Saved color identities and manual missing-slot handling remain compatible.

### Edge Cases
- No sharps, one color, no usable samples, sustained notes, weak flashes, late additional colors.
- Scan cancellation, read failure, invalid FPS, and slow individual reads.

## Requirements
### Functional Requirements
- FR-001: Default UI scan targets two complete, repeatedly confirmed color families.
- FR-002: Quick scan is bounded and must present partial results without silently applying them.
- FR-003: Review offers an explicit full scan even after a successful quick scan.
- FR-004: Full scan retains up-to-four-color discovery and baseline identity.
- FR-005: Cancellation and failures restore existing calibration and accepted alignment review.
- FR-006: New controls and explanations are translated in all production locales.

### Key Entities
- Scan mode: quick or full.
- Proposal: sampled colors, missing slots, warnings, mode, and scanned-frame count.

## Success Criteria
### Measurable Outcomes
- SC-001: An early two-color fixture requires at least 80% fewer discovery samples than the full scan, with the same four usable exemplars.
- SC-002: A missing-slot video returns quick review within the configured search bounds.
- SC-003: Full discovery still finds late third/fourth colors on deterministic fixtures.
- SC-004: Cancel/keep/retry preserve prior calibration in all regression cases.

## Assumptions
- Color families are note colors, not anatomical hand detection.
- Processing-time limits are cooperative: an in-flight video read can exceed the budget.
- Full Scan deliberately restarts discovery from the selected baseline, so it can reassess all colors consistently.
- Video-reader optimization is deferred; this feature removes unnecessary scan work first.
