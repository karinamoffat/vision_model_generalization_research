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

- H1 holds if, at a 5% budget, uncorrected escalation exceeds 10% at severity 3 for at least 3 of 5 corruptions.
- H3 holds if corrected escalation stays within 5 ± 1.5% at all severities while keeping at least 90% of clean event-level recall.

## Data

Licences are research-only. Confirm terms with the user before downloading.

- **ShanghaiTech Campus (primary for Nov 20):** 13 fixed-camera scenes, normal-only training videos, frame-level test labels. The scene ID is the prefix of the video name (e.g. `01_0014` is scene 01); verify against the actual files.
- **NWPU Campus (December):** many scenes and anomaly classes, including scene-dependent anomalies; per-scene normal training footage. Class labels make it the only option for H4. Verify label format on download.

Splits, per scene:

- `bank`: about 80% of normal training videos (split by video, not by frame), used for memory banks.
- `calib`: the remaining normal training videos, used only for thresholds and warm-up statistics. For threshold fitting, sample calib frames at least a few seconds apart (configurable, e.g. 3 s): consecutive frames are near-duplicates, and the threshold's guarantee assumes independent samples. Log the resulting count per scene; at least 59 spaced samples are needed to certify a 5% budget at 95% confidence, and more gives a tighter threshold.
- `test`: official test set. Never used for calibration or tuning.

Events: derive from frame labels as contiguous runs of anomalous frames per test video.

## Method

### Features

- Backbone: DINOv2 ViT-S/14, frozen: `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`.
- Use `forward_features(x)['x_norm_patchtokens']` (patches) and `['x_norm_clstoken']` (whole frame). L2-normalize all vectors.
- Input size must be a multiple of 14. Prefer 448x252 (32x18 = 576 patches) over 224x224 to keep aspect ratio and small objects. Record the choice in config.
- Frame stride: start with every 4th frame for test and every 8th for banks. Configurable.
- Extract once and cache as float16 `.npy` per video. Check disk usage early (about 440 KB per frame at 448x252).

### Screener variants (staged ablation)

- **S1 whole-frame:** kNN distance of CLS vector to the scene's CLS bank.
- **S2 patch-position:** for each grid position, kNN distance to bank vectors from the same position (optionally a 3x3 neighborhood to tolerate jitter; ablate). Frame score = max patch distance; also report top-1% mean.
- **S3 patch + motion:** add a motion vector per position, `f_t - f_{t-Δ}`, with its own bank. Z-score appearance and motion scores on `calib`, then take the max.
- Distance: cosine distance, k in {1, 3, 5}. Use plain torch matmul on GPU; banks are small enough that FAISS is unnecessary unless profiling says otherwise.
- Temporal smoothing: moving average over 3 sampled frames (ablate 1, 3, 5).

### Budget thresholds

- Budgets b (alpha) in {1, 2, 5, 10}%, confidence 1 - delta with delta = 5%. Anomalies are never used to set thresholds.
- Primary: binomial order-statistic threshold per scene, fit on spaced `calib` scores. Pick the largest k (calib scores left above the threshold) with P(Binomial(m, alpha) >= k + 1) >= 1 - delta; threshold = the (m - k)th smallest score; escalate when score > threshold. Guarantees true false-alarm rate <= alpha with probability >= 1 - delta, assuming independent samples and no shift. Reference: arXiv 2608.15090.
- Also report the plain quantile(1 - b) threshold for comparison.
- Expect clean-footage escalation slightly under budget; that margin is intended.

```python
from scipy.stats import binom
def binomial_threshold(scores, alpha=0.05, delta=0.05):
    s = np.sort(scores); m = len(s)
    for k in range(m - 1, -1, -1):
        if binom.sf(k, m, alpha) >= 1 - delta:
            return s[m - k - 1]
    raise ValueError("too few calibration samples to certify this budget")
```

### Corruptions

- Use the `imagecorruptions` package (ImageNet-C implementations): brightness, contrast, fog, snow, gaussian_noise, plus a custom gamma darkening for dusk or night. Severities 1 to 5.
- Apply to test frames before feature extraction.
- Temporal consistency rule (S3's motion signal reacts to any frame-to-frame change):
  - Static effects (brightness, gamma, contrast, fog, noise level): fixed parameters and seed per video. Gaussian noise still varies per frame by nature; note this when reading S3 results.
  - Dynamic effects (snow): default to a fixed pattern per video. Run a per-frame-random variant only as a separate, clearly labelled S3 stress test, since real precipitation moves.
  - Record the final choice in `notes/decisions.md`.
- Two regimes:
  - **Static:** one severity for the whole stream.
  - **Ramp:** severity increases gradually across the stream (mimics dusk). This is the regime that actually tests the rolling correction.

### Rolling correction (H3)

- Test videos are short, so build one continuous stream per scene by concatenating its test videos in order. Warm up the window with `calib` scores.
- Normalized score = (raw - rolling median) / rolling MAD over the last W sampled frames. Express W in seconds of footage and sweep it (e.g. 30 s, 2 min, 10 min, capped by stream length).
- Exclude escalated frames from the window update (contamination guard).
- Variants: camera-wide baseline vs per-grid-position baseline.
- Re-fit the threshold on normalized, spaced `calib` scores with the same binomial method and budgets.

## Metrics

- Frame-level micro AUC (standard; for comparability with published work).
- Realized escalation rate on **normal** test frames only, and budget error = realized minus target.
- Event-level recall at each budget: an event is caught if at least one of its sampled frames crosses the threshold.
- Recall vs budget curves (the cost-recall frontier), clean vs corrupted vs corrected.
- For the correction: detection delay in seconds, since slow-onset events can be absorbed into the baseline.

## Experiment order

1. Feature cache + S1 and S2 on clean ShanghaiTech. Sanity check: S2 AUC should land in the range reported for kNN baselines in the lit notes. If it is far below, debug before moving on.
2. S3 + smoothing and k ablations, clean. Budget curves for S1 to S3.
3. Commit `prereg.md`.
4. Static corruptions at severities 1 to 5 on the best clean variant: H1 and H2.
5. Ramp corruptions + rolling correction and window sweep: H3.
6. Report figures and draft.
7. (December) Repeat 1 to 5 on NWPU; H4 if time allows.

## Repo layout

```
configs/        # one YAML per experiment; every run reads config, never hardcoded values
data/           # gitignored; download scripts only
src/features.py # extraction + caching
src/banks.py    # memory banks, kNN scoring
src/screen.py   # S1-S3, smoothing, thresholds
src/corrupt.py  # temporally consistent corruptions, static + ramp
src/correct.py  # rolling baseline correction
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
