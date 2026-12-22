# Optimization 9: construct EFIT only for optimizer participants

Use the validated pair list to determine which local blocks need an optimizer equilibrium. Spectator buffers and collective participation remain unchanged; failed participant construction still refuses collectively.

Reviewer `perf09_review` found no invalid-pair, NULL-pointer, cleanup or communication defect. Three-rank spectator and four-rank split-3x tests pass; complete candidate histories exactly match optimization7 controls. Peak memory and timing effects remain to be measured.
