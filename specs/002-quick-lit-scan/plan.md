# Implementation plan

Owner: backend, with GUI review integration. Backlog TASK-29 owns status.

1. Parameterize the existing four-family stop guard for a requested count; retain confidence, temporal span, fresh-event and hue-consistency checks. Keep library full-scan defaults for existing tools; the app explicitly requests quick mode.
2. Bound the app quick pass to 60 seconds of video (finite positive FPS or 30 fallback) and a cooperative 15-second processing budget including refinement.
3. Add proposal mode metadata and a Full Scan decision in the existing review. Use a controller loop to rerun from the original baseline with unlimited duration and four-family stopping. Preserve one outer snapshot across both passes.
4. Show quick-scan limits in review, disable Use for empty results, retain cancellation and manual missing-slot handling.
5. Translate new text, regenerate static audit artifacts, run scanner/controller/dialog/localization/full-suite checks and an offscreen visual review.

No persisted config migration, main.py workflow, video-reader rewrite, or generated media commits.
