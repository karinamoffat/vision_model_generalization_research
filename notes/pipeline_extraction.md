# What the feature-extraction step does (plain-language note)

Command: `python scripts/extract_features.py --config configs/extract_features.yaml`
(ShanghaiTech, scenes 01 to 12; scene 13 has no test videos). Backbone: frozen DINOv2
ViT-S/14, frames resized to 448x252 (576 patches per frame). No training anywhere.

Each scene has its normal training videos split in half by video (bank / calib), plus the
official test videos. For each scene, in order:

1. **Bank.** Extract patch and whole-frame (CLS) features from every 8th frame of the
   bank videos and cache them to disk. This is the scene's memory of what normal looks
   like. A test patch is later scored by its cosine distance to the nearest bank patch at
   the same grid position (S2, k = 1).
2. **Calib.** Extract every 4th frame of the calib videos and score each one against the
   scene's bank right away, then keep only the scores (not the features) to save disk
   (decisions.md D25). These scores are what the split-conformal thresholds are fit on,
   so a threshold is set by normal footage only, never by test data or anomalies.
3. **Test (clean).** Extract every 4th frame of the test videos and cache the features.
   They are scored later, in a separate step, which is also the first place test labels
   are read (only inside `src/metrics.py`).

Output: feature cache `cache/features/<key>/`, calib scores `cache/calib_scores/<key>/`,
summary `results/calib_scores_shanghaitech.csv`, log `logs/extract_features.log`.
The job is resumable: finished files are skipped. Calib and test use the same stride (4)
so that the 3-frame smoothing spans the same amount of time in both.
