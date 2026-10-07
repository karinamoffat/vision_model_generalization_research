# Plan: Budget Stability of Normal-Only Video Anomaly Screeners Under Covariate Shift

## Context

Independent study, done on personal hardware with public data and open models. Output is a public-or-unlisted GitHub repo plus a 4 to 6 page technical report (not an arXiv preprint).

Hard deadline: clean + corruption results (H1 to H3 on ShanghaiTech) and a report draft by **Nov 20, 2026**.

## Research question

When a normal-only video anomaly screener is calibrated to a fixed escalation budget, does covariate shift (lighting, weather, visibility) break that budget, and can a simple training-free correction restore it without losing detection of semantic anomalies?

## Hypotheses

- **H1 (budget breaks):** as corruption severity increases, realized escalation rate on normal frames rises well above the calibrated budget.
- **H2 (novelty still separates):** under corruption, anomalous frames still score above corrupted normal frames (AUC stays high), so the fixed threshold is what fails, not the signal.
- **H3 (simple correction works):** a rolling per-camera baseline correction keeps escalation near budget across severities with a small loss in event-level recall.
- **H4 (stretch, NWPU only):** at equal budget, the normal-only screener retains more recall on held-out event types than a supervised screener trained leave-one-event-type-out.

The correction is a known technique (running robust statistics). The contribution is the measurement, not the fix. Never describe it as novel.

## Pre-registration (do before any corruption run)

Create `prereg.md`, fill in the numbers with the user, and commit it before running corruption experiments. Draft criteria:

- H1 holds if, at a 5% budget, uncorrected escalation exceeds 10% at severity 3 for at least 4 of the 6 corruptions.
- H3 holds if, at the 5% budget, using the pre-registered window W and the camera-wide baseline, under the ramp regime to each maximum severity 1 to 5 for each of the six corruptions: (a) corrected escalation on normal test frames, pooled across scenes, is at most 6.5%, and (b) event-level recall is at least 90% of the uncorrected screener's event-level recall on clean footage at the same budget.
  - Static-regime results, the per-frame snow variant, other budgets, other W values, and the per-position baseline are reported but do not decide H3.
  - The 1.5-point margin above 5% covers ordinary sampling noise, since the split-conformal guarantee holds on average over calibration draws, not for each threshold fit.
- Values to fix in `prereg.md` before any corruption run:
  - The primary window W, chosen after measuring per-scene test stream lengths (experiment step 2) and before any corrupted footage is scored.
  - The clipping constant `c` for the rolling correction (see Method).

## Data

Licences are research-only. Confirm terms with the user before downloading.

- **ShanghaiTech Campus (primary for Nov 20):** 13 fixed-camera scenes, normal-only training videos, frame-level test labels. The scene ID is the prefix of the video name (e.g. `01_0014` is scene 01); verify against the actual files.
- **NWPU Campus (December):** many scenes and anomaly classes, including scene-dependent anomalies; per-scene normal training footage. Class labels make it the only option for H4. Verify label format on download.

Splits, per scene:

- `bank`: about 50% of normal training videos (split by video, not by frame), used for memory banks. The split is 50/50 rather than 80/20 because ShanghaiTech's per-scene training footage is too short to leave enough spaced calib samples at 20% (`notes/decisions.md` D8).
- `calib`: the remaining normal training videos (about 50%), used only for thresholds and warm-up statistics. For threshold fitting, sample calib frames at least a few seconds apart (configurable, e.g. 3 s): consecutive frames are near-duplicates, and the threshold's guarantee assumes independent samples. Log the resulting count per scene; at least 19 spaced samples are needed for a 5% budget (99 for 1%), and more gives a more stable threshold. A scene without enough spaced calib samples for a given budget is left out for that budget (`notes/decisions.md` D21).
- `test`: official test set. Never used for calibration or tuning.

Events: derive from frame labels as contiguous runs of anomalous frames per test video.

## Method

### Features

- Backbone: DINOv2 ViT-S/14, frozen: `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`.
- Use `forward_features(x)['x_norm_patchtokens']` (patches) and `['x_norm_clstoken']` (whole frame). L2-normalize all vectors.
- Input size must be a multiple of 14. Prefer 448x252 (32x18 = 576 patches) over 224x224 to keep aspect ratio and small objects. Record the choice in config.
- Frame stride: start with every 4th frame for test and every 8th for banks. Configurable.
- Clean footage (banks, `calib`, clean test): extract once and cache as float16 `.npy` per video (about 440 KB per frame at 448x252).
- Corrupted test footage: corrupt, extract, and score in one pass, storing only the scores. Corrupted frames and features are not stored, due to limited disk space; regenerate them from the fixed corruption seeds if scoring changes.

### Screener

- **S2 patch-position (the screener for H1 to H3):** for each grid position, kNN distance to bank vectors from the same position. Frame score = max patch distance. Fixed settings, not tuned: cosine distance, k = 1, moving average over 3 sampled frames.
- Use plain torch matmul on GPU; banks are small enough that FAISS is unnecessary unless profiling says otherwise.
- Optional ablations, only after H3 and if time allows (clean and under shift):
  - **S1 whole-frame:** kNN distance of CLS vector to the scene's CLS bank.
  - **S3 patch + motion:** add a motion vector per position, `f_t - f_{t-Δ}`, with its own bank. Z-score appearance and motion scores on `calib`, then take the max.
  - S2 settings: k in {3, 5}; smoothing over 1 and 5 frames; top-1% mean instead of max; 3x3 neighborhood to tolerate jitter.

### Budget thresholds

- Budgets b (alpha) in {1, 2, 5, 10}%. Anomalies are never used to set thresholds.
- Only threshold method: split-conformal, per scene, fit on spaced `calib` scores. The threshold is the ceil((1 - alpha)(m + 1))-th smallest of the m calib scores; escalate when score > threshold. On average over calibration draws, the false-alarm rate is at most alpha, assuming independent samples and no shift. A scene needs at least 1/alpha - 1 spaced samples for a budget (19 for 5%, 99 for 1%), otherwise it is left out for that budget (`notes/decisions.md` D21).
- The binomial (PAC) threshold from arXiv 2608.15090 is not used (`notes/decisions.md` D22). That paper's own limitation, that its guarantee does not cover domain shift, is the motivation for measuring what happens under shift.
- Also report the plain quantile(1 - b) threshold for comparison.
- Expect clean-footage escalation close to budget, slightly under it.

```python
def split_conformal_threshold(scores, alpha=0.05):
    s = np.sort(scores); m = len(s)
    idx = math.ceil((1 - alpha) * (m + 1))
    if idx > m:
        raise ValueError("too few calibration samples for this budget")
    return s[idx - 1]
```

### Corruptions

- Six corruptions, used in both H1 and H3: brightness, contrast, fog, snow, and gaussian_noise from the `imagecorruptions` package (ImageNet-C implementations), plus a custom gamma darkening for dusk or night. Severities 1 to 5.
- Apply to test frames on the fly, immediately before feature extraction (see Features).
- Temporal consistency rule (S3's motion signal reacts to any frame-to-frame change):
  - Static effects (brightness, gamma, contrast, fog, noise level): fixed parameters and seed per video. Gaussian noise still varies per frame by nature; note this when reading S3 results.
  - Dynamic effects (snow): default to a fixed pattern per video. Run a per-frame-random variant only as a separate, clearly labelled S3 stress test, since real precipitation moves. It does not count toward H3.
  - Record the final choice in `notes/decisions.md`.
- Two regimes:
  - **Static:** one severity for the whole stream. Used for H1 and H2. For the correction, it is a stress test (a sudden step change): report escalation and the time the correction takes to recover, but it does not decide H3.
  - **Ramp:** severity increases gradually across the stream (mimics dusk), from clean to a maximum severity of 1 to 5. This is the regime that actually tests the rolling correction, and the only one that decides H3.

### Rolling correction (H3)

- Test videos are short, so build one continuous stream per scene by concatenating its test videos in order. Warm up the window with `calib` scores.
- Normalized score = (raw - rolling median) / rolling MAD over the last W sampled frames. Express W in seconds of footage.
- Primary W: one value fixed in `prereg.md`. Measure each scene's test stream length first; ShanghaiTech streams are only a few minutes per scene, so W must be well under the typical stream length and short enough to track a ramp. A window close to the stream length would be mostly `calib` warm-up and behave almost like no correction.
- W sweep (ablation only, does not decide H3): a few values around the primary, capped by stream length. Record the measured stream lengths and the chosen values in `notes/decisions.md`.
- Contamination guard (clipping): every raw score enters the window, but capped first at `rolling median + c * rolling MAD` (default c = 3; fixed in `prereg.md`). Gradual drift such as fog or dusk still moves the baseline, a little each frame, while a short event can only nudge it.
  - Clipping affects only the window update. Each frame's escalation decision uses its unclipped score.
  - Floor the rolling MAD at the scene's MAD on spaced `calib` scores. If the MAD collapsed toward 0 on a very still scene, the cap would equal the median, the baseline could never rise, and the normalized score would divide by near zero.
- Variants: camera-wide baseline (primary, decides H3) vs per-grid-position baseline (ablation).
- Re-fit the threshold on normalized, spaced `calib` scores with the same split-conformal method and budgets.

## Metrics

- Frame-level micro AUC (standard; for comparability with published work).
- Realized escalation rate on **normal** test frames only, and budget error = realized minus target. Pooled across scenes for hypothesis tests; per-scene values in the appendix, since per-scene streams are too short to give stable rates alone.
- Stability (secondary, does not decide H3): corrected escalation under corruption minus corrected escalation on clean footage, in percentage points.
- Event-level recall at each budget: an event is caught if at least one of its sampled frames crosses the threshold. The H3 reference is the uncorrected screener on clean footage at the same budget.
- Operator's view (reported for H1 and H3 on clean, corrupted and corrected footage; these do not decide either hypothesis):
  1. Share of all test frames that are escalated.
  2. Of the escalated frames, the share that contain an event (precision).
  3. Of the frames not escalated, the share that contain an event.
  - Test footage has far more event frames than real deployment, so metric 1 sits above the budget even for a screener working perfectly, and metrics 2 and 3 depend on how common events are. Read them as a picture of what an operator would see, not as a check against the budget. The budget check is the escalation rate on normal frames above; the detection check is event-level recall.
  - Computed only inside `src/metrics.py`, since they need test labels.
- Uncertainty: bootstrap confidence intervals, resampling events for recall and test videos for escalation. ShanghaiTech has only about 130 test events, so a 10% relative recall drop is roughly a dozen events.
- Recall vs budget curves (the cost-recall frontier), clean vs corrupted vs corrected.
- For the correction: detection delay in seconds, since slow-onset events can be absorbed into the baseline.

## Per-frame output

Every scoring run saves one row per scored test frame per condition, so any escalated or missed frame can be found and looked at afterwards. Columns:

- `video_id`, `frame_index` (original frame number in the video, from 0), `scene`.
- `condition`: clean, or corruption name and severity; regime (static or ramp); corrected or not.
- `score` (raw) and, for corrected runs, the normalized score.
- For each budget: `threshold` and `escalated` (0 or 1).
- Run provenance: commit, config hash, seed.

Event labels are not in this file (labels are read only inside `src/metrics.py`, which joins them in when computing results).

Finding the footage: `video_id` and `frame_index` map to a file with `frame_file(root, video_id, frame_index)` in `src/dataset_io.py`, i.e. `data/shanghaitech/testing/frames/<video_id>/<frame_index:03d>.jpg`. Training videos are `data/shanghaitech/training/videos/<video_id>.avi` (`train_video_file`). Corrupted images are not stored; any one can be regenerated from the fixed corruption seed.

## Experiment order

1. Clean feature cache, then S2 on clean ShanghaiTech. Sanity check: S2 AUC should land in the range reported for kNN baselines in the lit notes. If it is far below, debug before moving on. Clean budget curves and clean budget error per scene.
2. Measure per-scene test stream lengths (no labels or scores needed), choose the primary W and `c`, then commit `prereg.md`.
3. Static corruptions at severities 1 to 5: H1 and H2. Static step-change stress test for the correction.
4. Ramp corruptions + rolling correction at the primary W: H3. Then the W sweep and per-position baseline as ablations.
5. Report figures and draft.
6. If time before Nov 20: S1, S3, and S2 setting ablations, clean and under shift.
7. (December) Repeat 1 to 4 on NWPU; H4 if time allows.

## Repo layout

```
configs/        # one YAML per experiment; every run reads config, never hardcoded values
data/           # gitignored; download scripts only
src/features.py # extraction + caching
src/banks.py    # memory banks, kNN scoring
src/screen.py   # S2 (S1, S3 as ablations), smoothing, thresholds
src/corrupt.py  # temporally consistent corruptions, static + ramp
src/correct.py  # rolling baseline correction with clipping guard
src/metrics.py  # AUC, escalation, event recall, delay
scripts/        # one entry point per experiment step
results/        # CSV per run (config hash, seed, metrics); figures generated from CSVs
notes/          # lit.md, decisions.md
prereg.md
```

## Rules

- Fix seeds; log config hash and git commit with every results CSV.
- Test labels are used only in `metrics.py`.
- No training of any kind in S1 to S3 or the correction.
- Log every judgment call (strides, input size, splits) in `notes/decisions.md` so the report's methods section writes itself.
- Ask the user before scope changes, new datasets, or adding any VLM component.
