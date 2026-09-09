# Quick lit-key calibration

Approved in TASK-29 on 2026-09-08. This supersedes TASK-22's full-video discovery default for interactive calibration.

The app starts with a two-family quick scan: Natural and Sharp / Flat for each of the two note colors. It retains repeated-event, temporal-span, confidence, fresh-confirmation, and hue-consistency checks before stopping. A single flash is not enough. Discovery still supports up to four families and preserves saved family identities.

The initial search covers at most 60 seconds of video after the chosen no-key frame, or approximately 15 seconds processing, whichever comes first. The processing bound is cooperative, including checks during refinement; a video read already in progress cannot be interrupted.

Quick review offers Use These Examples, Keep Current Examples, Try Another Frame, and Full Scan (up to four colors). Empty results disable Use. Missing types in a discovered family retain the existing manual Set/Present workflow. Full Scan restarts from the original baseline through the remaining video with the historical four-family early-stop criteria, so additional colors can be discovered consistently. Cancel or Keep restores the original calibration across both passes.

The low-level scanning API retains full-discovery defaults for existing diagnostic callers. The GUI explicitly supplies two-family and time-budget settings. No configuration migration is required.

Verification: a deterministic ten-minute-equivalent fixture produced identical four RGB exemplars using 14 quick discovery samples versus 1,801 full samples (24 versus 1,811 frame-provider calls). These are synthetic work counts, not measured real-video decoding speed. A sequential video reader remains a possible separate optimization.
