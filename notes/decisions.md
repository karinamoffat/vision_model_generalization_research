# Decisions

Judgment calls, deviations and findings, with reasons. The report's methods section is
written from this file. Cleaned and brought up to date on 2026-10-16: entries describe
the current state only; superseded material was removed (it stays in git history, see
`git log -p notes/decisions.md`). D-numbers are kept so `notes/log.md` and `plan.md`
references still resolve. A number with no entry below was merged into another entry or
withdrawn, and says so in the "Withdrawn / superseded" list.

Status at 2026-10-16: plan step 1 (clean features, S2 scoring, clean evaluation) is done.
Clean S2 does not hold its budget (D28). `prereg.md` does not exist yet; no corruption
experiment has been run.

---

## Open questions for the user

- **Q-A. How to proceed given the clean result (D28).** At 5%, clean escalation on normal
  frames is 60.5% pooled, driven by scenes whose test camera view differs from training.
  Nothing has been changed. Options and the choice are the user's. `prereg.md` (plan
  step 2) is waiting on this, because W, `c` and the H1/H3 baselines depend on it.
- **Q-B. Compute and disk for the corruption grid.** 6 corruptions x 5 severities, CPU
  only (D2, 0.163 s/frame). Under the old projection (`results/project_cost.csv`) the grid
  is about 14.6 h and 132 GiB if corrupted features were cached. That CSV is stale: it
  uses published ShanghaiTech counts and the old 80/20 split. `plan.md` already says
  corrupted footage stores scores only (no feature cache), which removes the disk problem;
  the time estimate is not re-projected on counted frames. Needs re-projection and a
  go-ahead (more than 1 h of compute) before step 3.
- **Q-C. `prereg.md` constants.** Still to fix with the user before it is committed: the
  primary window W (after measuring stream lengths), the clipping constant `c`, and
  whether the H1/H3 criteria stay as the absolute thresholds now in `plan.md`
  (H1: more than 10% at severity 3 for at least 4 of 6 corruptions; H3: at most 6.5%
  escalation and at least 90% of clean recall). See "Withdrawn" for the paired-ratio idea.
- **Q-D. Adaptive conformal inference (D14).** Not implemented, no pass/fail criterion,
  listed as future work in `notes/lit.md`. Decide whether it goes into scope.

---

## Environment and tooling

### D1. Virtualenv on Python 3.12.6, not the machine default 3.14.5

PyTorch publishes no wheels for CPython 3.14. `.venv` is built from
`C:\Users\karin\AppData\Local\Programs\Python\Python312\python.exe`. Reproducing needs 3.12.

### D2. CPU-only inference: this machine has no CUDA GPU

The only adapter is Intel Iris Xe. `torch.cuda.is_available()` is False (re-checked
2026-10-16, torch 2.14.0+cpu, installed from `https://download.pytorch.org/whl/cpu`).
`plan.md` mentions GPU matmul for kNN; kNN runs on CPU in torch and is fast enough
(about 8 to 63 ms per frame). Feature extraction is the bottleneck: 0.163 s per frame at
batch 1 and 4 threads (D7). Batch size 1 is used for extraction.

### D3. Install hygiene

An interrupted `pip install --upgrade pip` once broke the venv, which was deleted and
rebuilt, with pip left at its bundled 24.2. Do not pipe installer output through `tail`
when the exit code matters.

### D7. Measured CPU throughput for DINOv2 ViT-S/14

`results/bench_backbone.csv` (448x252, CPU, 4 threads): 0.163 s/frame at batch 1 (6.1 fps);
batch 4 and 8 are slower per frame (0.238 and 0.273 s). A frame's patch features are 432 KB
in float16 (576 patches x 384 dims), matching `plan.md`'s estimate.

---

## Code design

### D4. `roc_auc` is implemented independently of sklearn

A tie-corrected rank (Mann-Whitney) implementation, so the required test against
`sklearn.metrics.roc_auc_score` is not a tautology (random data and heavily tied scores).
sklearn is a test-only dependency.

### D5. Escalation is strictly `score > threshold`, everywhere

Strict inequality is what makes "a fraction alpha of calibration scores remain above the
threshold" hold when scores tie the threshold. `escalation_rate`, `event_recall` and
`detection_delay` all use it.

### D6. Label containment and split disjointness

`src/metrics.py` holds the only label-reading code and takes labels as an explicit
argument. `src/thresholds.py` has no label parameter anywhere. Disjointness of `bank`,
`calib` and `test` is enforced in `src/splits.py` and covered by tests (see D19 for how
it is checked).

### D10. Calibration noise from a closed form

A threshold at the (k+1)-th largest of m calibration scores has realized false-alarm rate
distributed exactly Beta(k+1, m-k) for any continuous score distribution (mean (k+1)/(m+1)).
Implemented as `realized_rate_beta` in `src/thresholds.py` and checked against simulation
in `tests/test_thresholds.py`. This is why the guarantee is marginal over calibration
draws, and why `plan.md` allows a 1.5-point margin above 5% for H3.

### D13. Test-side uncertainty: cluster bootstrap over whole test videos

Frame-level escalation within a video is autocorrelated, so naive frame-level CIs are far
too narrow. `bootstrap_escalation_ci` resamples test videos; `bootstrap_recall_ci` resamples
events. There are 107 test-video clusters, very unevenly spread over scenes (D18).

---

## Data

### D16. ShanghaiTech obtained from a OneDrive share, under its research-only licence

The user downloaded `data/raw/splits.zip` (`shanghaitech.tar.gz` in seven parts plus the
readme) through the browser; anonymous API access returned 401. Archive entries are owned
by `liuwen` and dated 2017-10-18, consistent with the original release; whether the share
is the authors' own was not independently confirmed. Per-part SHA-256 hashes are in
`results/data_parts_shanghaitech.csv`.

### D17. Selective extraction

The archive is 22.14 GiB uncompressed, of which `testing/test_pixel_mask/` is 15.61 GiB.
Pixel masks are not used by any plan metric, so only `testing/frames`,
`testing/test_frame_mask` and `training/videos` were extracted (about 6.5 GiB), streamed
from the zip into `tar` (`scripts/extract_shanghaitech.py`) with no merged copy. The user
keeps `splits.zip`, so masks can be extracted later. Python's `tarfile` streaming was
rejected after measurement (about 6 MB/s vs about 150 MB/s for C `tar`).

### D18. Only 12 of the 13 scenes have test videos

Scene 13 has 7 training videos and no test videos, so it enters no test metric. Counted
from the verified manifest (`results/data_manifest_shanghaitech.csv`): 107 test videos
(40,791 frames), 330 training videos (274,515 frames), all 856x480.

| Scene | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test videos | 34 | 3 | 10 | 9 | 8 | 6 | 8 | 12 | 1 | 5 | 1 | 10 | 0 |
| training videos | 83 | 15 | 6 | 20 | 66 | 30 | 8 | 49 | 10 | 11 | 10 | 15 | 7 |

Scenes 09 and 11 have one test video each (361 and 337 frames, about 15 s at an assumed
24 fps), so their per-scene rates rest on one stream. This reinforces pooling across scenes
for hypothesis tests and constrains W for H3. Scene 03 has only 6 training videos (3 bank,
3 calib), which is why its calib count is low (D21).

### D19. Training and test video IDs use different formats; disjointness checked by provenance

Training IDs are `SS_NNN` (`01_068`), test IDs are `SS_NNNN` (`01_0014`); the scene is the
prefix before `_` in both. A raw-string check that no test ID is in `bank` or `calib`
would pass trivially, and it is not known whether the two numberings refer to the same
recordings. `src/splits.py` therefore checks provenance: every `bank` and `calib` video
comes from `training/videos/`, every test video from `testing/frames/`, and each video is
in exactly one split.

### D20. Mixed frame rates; test frames carry no fps

251 training videos are 24 fps and 79 are 25 fps, mixed within scenes 02, 04, 07, 09 and
10; scenes 03, 11, 12 are all 25 fps. Test footage is JPG frames with no recorded rate.
Anything in seconds (calib spacing, W) is converted with each training video's own fps;
for test frames **24 fps is assumed** (`test_fps_assumed` in `configs/make_splits.yaml`),
which is at most 4% off. `fps: 24` in `configs/_base_shanghaitech.yaml` is only a default
and is wrong for 25 fps videos. Input size: 856x480 (aspect 1.783) to 448x252 (1.778) has
no meaningful distortion.

### D24. Per-frame output file; video ID maps to a file by a fixed rule

Every scoring run saves one row per scored test frame per condition (`plan.md`, "Per-frame
output"). Labels are not in it; `src/metrics.py` joins them in. Test frames are
`data/shanghaitech/testing/frames/<video_id>/<frame_index:03d>.jpg`, training videos
`data/shanghaitech/training/videos/<video_id>.avi`, via `frame_file` and `train_video_file`
in `src/dataset_io.py`. A test checks every manifest video resolves to a real file. Three
digits suffice (all 40,791 files are named `NNN.jpg`).

---

## Calibration design

### D8. 50/50 bank/calib split by video

`plan.md` originally said about 80/20. At 3 s spacing that gave too few calib samples to
certify even a 5% budget, so the split is 50/50 (adopted in `plan.md` and
`configs/_base_shanghaitech.yaml`; user's decision). Result: 168 bank and 162 calib videos
(seed 0), no leakage (`results/splits_shanghaitech.csv`). The earlier projection of about
146 spaced samples per scene assumed an even 13-scene split and was wrong: counted values
range from 15 to 533 (D21).

Rejected: **leave-one-video-out cross-fitting** (cross-conformal, loses the exact
finite-sample guarantee, and this study is about a guarantee failing under shift) and
**extra footage** (thresholds are per camera, no more footage from these cameras exists,
and other sources would add covariate shift to the clean baseline).

### D22. Split-conformal is the only threshold method; PAC dropped

The threshold is the ceil((1-alpha)(m+1))-th smallest of the m spaced calib scores;
escalate when score > threshold. The guarantee is marginal: at most alpha on average over
calibration draws, assuming independent samples and no shift. A scene needs at least
1/alpha - 1 spaced samples (99 for 1%, 49 for 2%, 19 for 5%, 9 for 10%) or it is left out
for that budget. The plain quantile(1-b) threshold is reported next to it. The user decided
PAC is unnecessary: one threshold near the budget on clean footage keeps deviations under
corruption easy to read. `plan.md` says the same. `binomial_threshold`,
`min_calib_samples` and their tests were deleted (commit c90447f). Hypothesis H1b (PAC
violation rate) is dropped.

### D21. Scenes left out per budget (counted, final for the 3 s spacing)

Rule, fixed before any corruption run and using training footage only: a scene is used for
a budget only if its spaced calib count m meets the minimum above; scene 13 enters no test
metric (D18); for H3 only, a scene whose test stream is not well above W is left out and
stays in H1 and H2 (W not yet chosen); excluded scenes stay in the clean results and are
listed in the report. Counts are `m_spaced` in `results/clean_thresholds_shanghaitech.csv`
(the same as `results/split_support_shanghaitech.csv` at 3 s).

| Scene | m | Left out for |
| --- | --- | --- |
| 03 | 15 | 1%, 2%, 5% (only 10% works) |
| 07 | 23 | 1%, 2% |
| 02 | 50 | 1% |
| 09 | 71 | 1% |
| 10 | 62 | 1% |
| 11 | 62 | 1% |
| 13 | 25 | no test videos |

In for every budget: 01 (533), 04 (110), 05 (395), 06 (158), 08 (320), 12 (99, exactly the
minimum for 1%). Pooled clean results therefore cover 6 scenes at 1%, 10 at 2%, 11 at 5% and
12 at 10% (`n_scenes` in `results/clean_metrics_shanghaitech.csv`).
At 2 s spacing scene 03 would reach 5% (m = 22), but 3 s is the spacing used (D27). The
split seed is fixed at 0 and not tuned; m for small scenes would change with another seed.

### D27. Clean scoring details; evaluation conventions

- **Calib spacing for thresholds:** every `ceil(fps * 3 s / 4)`-th stride-4 sampled frame of
  each calib video (18 at 24 fps, 19 at 25 fps), from its first sampled frame, on the
  smoothed calib scores (the screener's output). The data-driven autocorrelation-based
  spacing rule that was proposed earlier was **not adopted**: 3 s is used as in `plan.md`
  and no autocorrelation code exists. Whether 3 s is long enough for independence is
  untested.
- **Events** come from full-resolution labels. An event with no stride-4 sampled frame
  cannot be caught or missed, so it is excluded from recall and counted: 6 of 194 events.
  `plan.md`'s "about 130 test events" is out of date; the labels give 194.
- **Within-video AUC** is the unweighted mean over videos containing both classes
  (105 of 107).

---

## Screener and feature extraction

### D25. Disk plan: bank and test features cached; calib keeps scores only

User choice on 2026-10-07. Bank is sampled every 8th frame (17,752 frames) and clean test
every 4th (10,278 frames); both are cached as float16 (about 12 GB on disk). The calib half
(every 4th frame) is extracted, scored against its scene's bank, and only the scores are
kept (`results/calib_scores_shanghaitech.csv`, 32,971 rows, 159 calib videos; scene 13's 3
are skipped). If scoring settings change (k, smoothing, top-1% mean, 3x3 neighbourhood),
the calib half must be re-extracted (about 1.5 h). Calib is sampled every 4th frame, like
test, so the smoothing window spans the same stretch of time.

### D26. Scoring details the plan left open

- **Smoothing** is trailing within one video: the mean of the last 3 sampled frames (fewer
  at a video's start). It uses no future frames and never crosses a video boundary.
- **Calib frames are rounded through float16** before scoring, like the cached test features.
- **Preprocessing:** resize 856x480 to 448x252 with area interpolation, ImageNet mean/std
  normalization, float32 compute, L2-normalized features.
- **Frame score** is the largest patch distance; the patch distance is cosine distance to
  the nearest bank patch **at the same grid position** (k = 1, `src/banks.py`).
- **Batch size 1** for extraction (fastest per frame, `results/bench_backbone.csv`).
- **Determinism:** a full fresh re-extraction of scene 09 reproduced 18 feature files and
  1,282 calib scores exactly (max abs diff 0 on CPU).

---

## Metrics

### D23. Operator's-view metrics reported alongside the deciding ones

Share of all frames escalated, precision of escalated frames, and the event share among
non-escalated frames are reported for H1 and H3. They decide nothing: the budget is a
promise about normal frames only, and ShanghaiTech test footage is dense with events. The
deciding metrics are escalation on normal frames (budget check) and event-level recall
(detection check). All of these read labels, so they live only in `src/metrics.py`.

---

## Findings

### D28. Clean S2 does not hold its budget; test and train camera views differ

Results (`results/clean_metrics_shanghaitech.csv`, `clean_auc_shanghaitech.csv`, commit
b5174f0, split-conformal thresholds, 11 scenes at 5%):

- Pooled escalation on normal test frames: 38.9% at 1%, 48.7% at 2%, **60.5% at 5%** (95%
  CI 50.1 to 70.7, budget error +55.5 points), 59.0% at 10%.
- AUC: pooled micro 0.552, within-video mean 0.697 (105 videos), shuffled scores 0.497
  (sanity check passes). Per-scene micro AUC ranges from 0.41 (05) to 0.81 (06 and 07).
- Per-scene escalation on normal frames at 5% (n normal frames in brackets): 05 100% (793),
  07 100% (627), 12 100% (242), 04 81% (725), 08 54% (440), 01 37% (1,775), 06 10% (195),
  10 1.8% (170), 02 0% (125), 09 0% (70), 11 0% (50). Scene 03 is not eligible at 5% (D21);
  at 10% it escalates 0.8% of 726 normal frames (budget error -9.2 points).

**Reading these numbers:** scenes 02, 03, 09, 10 and 11 **under**-escalate, not
over-escalate, and they are not calibrated either. Their small `m` makes thresholds noisy
(scene 03 uses the largest of 15 calib scores at 10%); that explanation is untested. An
earlier version of this entry called scenes 03, 11 and 02 "the closest to calibrated" from
the median test/calib score ratio (1.03 to 1.19). That is a score-level indicator, not the
budget check, and it should not be read as calibration.

**Why scenes 04, 05, 07, 12 fail** (label-free diagnostics, `scripts/diagnose_shift.py`,
`results/diag_*.csv`; only 40 test and 15 to 40 calib frames per scene, so read ratios of
medians): test score quantiles sit almost entirely above calib scores (scene 07 test 5th
percentile 0.91 vs calib max about 0.62). S2 matches patches at the same grid position, so a
shifted or zoomed test view makes nearly every patch novel.
- **JPEG vs AVI codec: ruled out.** Re-encoding calib frames at quality 95 or 75 changes the
  median score by 0.95 to 1.08x.
- **Position-free matching does not remove the shift** (test/calib median ratio, same-position
  to position-free: 04 1.71 to 2.21, 05 2.55 to 2.13, 07 2.28 to 2.35, 12 2.36 to 2.05;
  control scene 03 1.18 to 1.02). The shift is not a pure translation: test frames contain
  content absent from the bank at any position (zoom, a different part of the scene, or an
  appearance change).
- **View alignment (median image, bank vs test; bank vs calib controls are 0.0 to 0.5 px of
  856):** scenes 05, 07, 12 far off (shift 121, 164, 132 px; NCC 0.34, 0.19, 0.73), 04
  moderate (12.6 px, NCC 0.83), 01 slight (2 px, NCC 0.83), and 02, 03, 06, 08, 09, 10, 11
  aligned (NCC 0.93 or higher).
- **Scene 08 is the exception:** aligned view (NCC 0.95), yet 54% escalation at 5% and a 2.3x
  median ratio. Cause unknown.

No method change has been made (`instructions.md`: do not change the method to force the
budget). Image inspection was limited to one train and one test frame in scenes 05 and 07.
How to proceed is open question Q-A.

---

## Withdrawn / superseded

- **D9** (split-conformal made primary, PAC kept as a tested certificate): the primary
  choice stands and is now D22; PAC and H1b were dropped. Its table of expected clean
  escalation at m = 146 used a projected m and is not valid for the counted m (D21).
- **D11** (H1 and H3 criteria as paired clean-vs-corrupted ratios): not adopted. `plan.md`
  uses absolute criteria (H1 above 10% at severity 3; H3 at most 6.5% and at least 90% of
  clean recall). The motivating argument, that "5 +/- 1.5%" is unreachable, applied to the
  PAC threshold at m = 146 and does not apply to split-conformal. The clean result (D28)
  shows a larger issue: a clean baseline far from budget makes any absolute H3 criterion
  hard to meet in the affected scenes. Revisit under Q-A and Q-C.
- **D12** (data-driven calibration spacing from score autocorrelation): not adopted; see D27.
- **D14** (adaptive conformal inference as exploratory baseline): not implemented; see Q-D.
  The constraint that ground-truth labels must never enter an ACI update still holds.
- **D15** (`prereg.md` cannot be amended after commit; it is committed at plan step 2,
  after the clean runs and before any corruption run): the rule stands as a project
  instruction in `instructions.md`. The clean runs are done and `prereg.md` is not yet written.
- Earlier open questions Q1 to Q4: Q1 is now Q-B, Q2 (download) is closed by D16, Q3 is
  now Q-C, Q4 (amend `plan.md` for split-conformal) is closed by D22.
