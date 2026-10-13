# Decisions

Judgment calls and deviations, with reasons. The report's methods section is
written from this file. Newest last.

---

## 2026-09-30 — Session 1: environment and repo setup

### D1. Virtualenv on Python 3.12.6, not the machine default 3.14.5

The default interpreter on this machine is CPython 3.14.5; PyTorch publishes no
wheels for 3.14. `.venv` is built from
`C:\Users\karin\AppData\Local\Programs\Python\Python312\python.exe`. Anyone
reproducing this needs 3.12.

### D2. CPU-only inference: this machine has no CUDA GPU

The only adapter present is Intel Iris Xe integrated graphics; `nvidia-smi` is
absent and `torch.cuda.is_available()` is False. Installed the CPU wheel index
(`--index-url https://download.pytorch.org/whl/cpu`).

**This contradicts `plan.md`**, which assumes "plain torch matmul on GPU" for kNN
and implicitly assumes GPU feature extraction. kNN against small banks is fine on
CPU; feature extraction over many corruption variants may not be. Measured
throughput and the resulting scope question are recorded in D7 / Q1 below.

### D3. Rebuilt `.venv` once after breaking pip

`pip install --upgrade pip` inside the fresh venv was interrupted, leaving a
half-written `~ip` directory and an unimportable `pip._internal.cli`. Two installs
appeared to succeed because their output was piped through `tail`, which masked a
non-zero exit. Deleted and recreated the venv, and left pip at its bundled 24.2.
Lesson applied going forward: do not pipe installer output through `tail` when the
exit code matters.

### D4. `roc_auc` is implemented independently of sklearn

`instructions.md` requires a test that AUC matches
`sklearn.metrics.roc_auc_score`. If `src/metrics.py` simply called sklearn, that
test would be a tautology. So `roc_auc` is a tie-corrected rank (Mann-Whitney)
implementation, and the test compares it against sklearn on random data and on
heavily tied scores. sklearn stays a test-only dependency for this purpose.

### D5. Escalation is strictly `score > threshold`, everywhere

`binomial_threshold` returns an observed calibration score, so frames tied exactly
with the threshold are common enough to matter. Strict inequality is what makes
"k scores remain above the threshold" true, and therefore what the binomial
guarantee is stated over. `escalation_rate`, `event_recall` and `detection_delay`
all use the same strict comparison.

### D6. Label containment is enforced by module boundary

`src/metrics.py` carries the only label-reading functions and takes labels as an
explicit argument; `src/thresholds.py` has no label parameter anywhere in its
signature, so a calibration path cannot accidentally receive one. The `bank`/
`calib`/`test` disjointness assertion belongs in the split code and is not written
yet (see Q2).

### D7. Measured CPU throughput for DINOv2 ViT-S/14

See `notes/log.md` for the measured figure and `results/bench_backbone.csv` for the
raw numbers. Recorded here because it drives the scope question below.

---

## Open questions for the user

**Q1. Compute and disk budget vs. the corruption grid.** `plan.md` step 4 asks for
6 corruptions x 5 severities on the best clean variant. Each variant needs its own
pass of feature extraction over the test stream, and `plan.md` also asks for
float16 patch-feature caching (~440 KB/frame at 448x252). On CPU, and with ~39 GB
free on C:, the full grid as written looks likely to exceed both the 1-hour and
50-GB thresholds that `instructions.md` says to ask about. Options to put to the
user once the measured throughput is in: score corrupted variants streaming
(no feature cache), raise `stride_test`, cut to 2-3 scenes for the corruption
sweep, or drop to 3 severities {1, 3, 5}.

**Q2. ShanghaiTech download.** Research-only licence, nothing downloaded yet.
Needs the user's go-ahead and a confirmed source URL before splits, the
`bank`/`calib`/`test` disjointness assertion, or any of `plan.md` step 1 can be
written against real files.

**Q3. `prereg.md` numbers.** `plan.md` carries draft H1/H3 criteria and says to
fill them in with the user. It must be committed before step 4, and never edited
after. Not created this session, since the criteria are the user's call.

---

## 2026-09-30 — Session 1 (cont.): calibration redesign after expert review

Context: the open questions Q1-Q3 above were put to an external expert reviewer.
Their advice was verified against the shipped code before being adopted; every
claim below was reproduced (see `tests/test_thresholds.py` and
`results/calibration_design.csv`), not taken on trust.

### D8. Calib split raised from 20% to 50%; cross-fitting and extra data rejected

`plan.md` specifies ~80/20 bank/calib. At 3 s spacing that yields m ~ 58 spaced
samples per scene, below the m >= 59 needed to certify even a 5% budget. Raised to
50/50, giving m ~ 146. The bank drops to ~1,320 frames/scene (760k patch vectors),
which is ample for kNN.

Two alternatives were considered and rejected:

- **Leave-one-video-out cross-fitting** would give m ~ 293 with a larger bank at
  negligible cost (kNN scoring measured at 8-63 ms/frame; banks are index views
  over cached features). Rejected because it is cross-conformal, not
  split-conformal: the exact finite-sample guarantee is lost, and this study is
  *about* a guarantee failing under shift. Not worth the ambiguity, and it does not
  change any conclusion, since H1's effect is large relative to calibration noise
  either way.
- **Sourcing additional video** cannot help. Thresholds are per-camera, so only
  more footage from the same 13 cameras would raise m, and none exists publicly.
  Mixing in other sources would inject covariate shift into the calibration set,
  contaminating the clean baseline with the effect under study.

### D9. Primary threshold changed to split-conformal (marginal); PAC demoted to a certificate under test

**This deviates from `plan.md`, which names the binomial PAC threshold as
primary.** `plan.md`'s "Budget thresholds" section needs amending to match.

The PAC threshold (false-alarm rate <= alpha with probability >= 1 - delta for the
calibration set actually drawn) is necessarily conservative at small m. The standard
split-conformal threshold — the ceil((1-alpha)(m+1))-th smallest calib score —
carries the weaker *marginal* guarantee (<= alpha in expectation over calibration
draws) and is much tighter. The distinction is Vovk (2012) on conditional validity;
the conservatism is the price of the stronger promise, not a defect. Measured
consequences at m = 146 (`results/calibration_design.csv`):

| budget | marginal clean mean | PAC clean mean | marginal m_min | PAC m_min |
| --- | --- | --- | --- | --- |
| 1% | 0.68% | ineligible | 99 | 299 |
| 2% | 1.36% | ineligible | 49 | 149 |
| 5% | 4.76% | 2.04% | 19 | 59 |
| 10% | 9.52% | 6.12% | 9 | 29 |

So the marginal threshold makes **all four budgets eligible at m = 146**, which the
PAC threshold never can on this dataset. It becomes the operating threshold.

The PAC threshold is kept, but reframed as an object of study rather than a tool:
its promise is "at most a delta fraction of calibration sets give a false-alarm rate
above alpha", so the direct test is a **violation rate** across
(scene x corruption x severity) cells — clean should show at most ~5% of scenes
exceeding alpha. This is a sharper test of "the certificate breaks under shift" than
the original draft criteria, and it is precisely the limitation stated in
arXiv 2608.15090 (notes/lit.md #5). With 13 scenes it is coarse, so pool over
corruptions and severities. Registered as H1b.

### D10. Calibration noise computed from a closed form, not simulated

A threshold at the (k+1)-th largest of m calib scores has realized false-alarm rate
distributed exactly **Beta(k+1, m-k)** for any continuous score distribution, with
mean (k+1)/(m+1). Verified against simulation at four (m, k) pairs and four score
distributions (lognormal, Pareto, uniform, Gaussian) in `tests/test_thresholds.py`.
Implemented as `realized_rate_beta`. Earlier Monte-Carlo estimates of the same
quantity are superseded: the closed form is exact and involves no seed.

### D11. H1 and H3 criteria will be paired ratios, not absolute distances from nominal budget

The original draft criterion for H3 — "corrected escalation stays within
5 +/- 1.5%" — is unreachable at any attainable m. Under the PAC threshold at
m = 146 the screener escalates at 2.04% on clean footage, failing the 3.5-6.5% band
before any corruption is applied. Even m = 2000 per scene only reaches 4.19%.

Fix: corruption is applied to the *same* test frames evaluated clean, with the same
threshold, so criteria stated as clean-vs-corrupted **ratios** cancel whatever
conservatism the threshold has. Ratios also absorb the ordinary train-normal to
test-normal gap, which would otherwise be confounded with the corruption effect.
Ratios are scale-free, so they can be fixed without knowing the clean value — which
keeps `prereg.md` honest even though `plan.md` sequences it after the clean runs.

This also resolves a framing problem noted earlier: at small m the threshold's
safety margin is large enough that corruption could triple the operational
false-alarm rate while barely breaching nominal alpha. "Above budget" and "worse
than delivered" are different events at small m; the paired form measures the
second and H1b measures the first.

### D12. Spacing will be set by a data-driven rule on calibration scores

`plan.md`'s 3 s is an example, not a derived value. No route gives an exact
certificate under temporal dependence: split conformal stays approximately valid
under beta-mixing (Oliveira et al.; Chernozhukov, Wuthrich and Zhu on conformal
inference for time series) but the penalty depends on mixing rates that cannot be
estimated reliably from this data; block bootstrap gives intervals, not
certificates; effective-sample-size corrections are heuristics. So instead of
assuming independence at 3 s, pre-register a rule: **per scene, the smallest lag at
which calibration-score autocorrelation falls below 0.1.** Uses no test data. If it
returns 1 s, m roughly triples honestly; if 8 s, we learn 3 s was optimistic.

### D13. Test-side uncertainty via cluster bootstrap over whole test videos

Frame-level escalation rates within a video are autocorrelated, so naive
frame-level CIs are far too narrow. Resample whole test videos.

### D14. Adaptive conformal inference added as an exploratory baseline only

ACI (Gibbs and Candes 2021, already in notes/lit.md as future work) is the
comparison reviewers will expect for H3. Without labels it can only react to total
escalations, so it targets total escalation rate rather than false-alarm rate and
will tighten during anomaly bursts. Two constraints: ground-truth labels must never
enter the ACI update (that would breach the labels-only-in-metrics rule), and
ShanghaiTech test streams are far denser in anomalies than real deployment, so
suppression will look worse here than in practice — to be stated explicitly.
Registered as exploratory with no pass/fail criterion.

### D15. `prereg.md` cannot be amended after commit

`instructions.md` says never to edit `prereg.md` after commit; deviations go here
instead. So the dated-amendment route the external reviewer suggested is not
available. What makes this workable is `plan.md`'s experiment order: `prereg.md` is
committed at step 3, *after* the clean runs (steps 1-2) and before any corruption
run. Clean measurements are therefore in hand when the criteria are fixed, and the
paired-ratio form (D11) means seeing clean numbers gives no latitude to game them.

---

## Open questions for the user (revised)

**Q1 (was compute/disk).** Unchanged and still open: the 6 x 5 corruption grid
projects to 14.6 h and 132 GiB of cached features against ~39 GB free
(`results/project_cost.csv`). kNN scoring adds 1.4-11 min per scene per pass,
measured but not yet folded into that CSV. Needs a scope decision: stream corrupted
variants without caching, raise `stride_test`, or cut severities to {1, 3, 5}.

**Q2 (was dataset download).** Unchanged. Nothing downloaded; research-only licence.
Now also blocking because the per-budget eligibility rule (D9) depends on *counted*
per-scene calib samples, and the counts used throughout
`results/calibration_design.csv` are published figures assuming 13 scenes split
evenly, which they will not be.

**Q3 (was prereg numbers).** Narrowed to four constants the user must pick: the H1
ratio (reviewer suggested 2x), the H3 ratio (1.25x), the H2 AUC tolerance (0.05),
and the H3 recall retention (90%). Suggestions come from the external reviewer; the
choice is the user's.

**Q4 (new).** `plan.md`'s "Budget thresholds" section still names the PAC threshold
as primary and lists budgets {1, 2, 5, 10}% with no eligibility rule. It needs
amending to match D9 and D12. Waiting on the user before editing `plan.md`.

---

## 2026-10-07 — Session 2: ShanghaiTech download and extraction

### D16. ShanghaiTech obtained from a OneDrive share; user approved under its research-only licence

Closes Q2. The user supplied a OneDrive folder link
(`https://1drv.ms/f/c/303FB25922AAD438/AjjUqiJZsj8ggDD-HQEAAAA`) and downloaded it
through the browser, because anonymous API access to the share returned 401 (the
account is on Microsoft's SharePoint backend). The download is `data/raw/splits.zip`:
`shanghaitech.tar.gz` split into seven parts plus the release readme. Archive
entries are owned by `liuwen` and dated 2017-10-18, consistent with the original
release; whether this share is the authors' own was not independently confirmed.
Per-part SHA-256 hashes are in `results/data_parts_shanghaitech.csv`, so any other
copy of the release can be checked against this one.

### D17. Selective extraction: pixel masks not extracted; merged archive never written

The full archive is 22.14 GiB uncompressed, of which `testing/test_pixel_mask/` is
15.61 GiB. Nothing in `plan.md` uses pixel masks: AUC, escalation, event recall and
delay all use frame-level labels (`test_frame_mask/`). Extracted only
`testing/frames`, `testing/test_frame_mask`, `training/videos` (~6.5 GiB). The parts
are streamed from the zip into `tar` (`scripts/extract_shanghaitech.py`), giving the
same bytes as the readme's `cat` + extract without a 6.5 GB merged copy. The user
keeps `splits.zip`, so pixel masks can be extracted later (e.g. for a localization
figure or for debugging S2) without re-downloading.

Python's `tarfile` streaming was rejected after measurement: ~6 MB/s uncompressed
on this archive (it is ~80x compressible in the mask section) against ~150 MB/s
for C `tar`.

### D18. Only 12 of the 13 scenes have test videos

From the archive listing: scene 13 has 7 training videos and no test videos, so it
contributes to no test metric and is excluded from H1 to H3. Test videos per scene:
01: 34, 02: 3, 03: 10, 04: 9, 05: 8, 06: 6, 07: 8, 08: 12, 09: 1, 10: 5, 11: 1,
12: 10 (107 total). Scenes 09 and 11 have a single test video each, so their
per-scene escalation rests on one stream; this reinforces pooling across scenes
for hypothesis tests (`plan.md` Metrics). The cluster bootstrap over test videos
(D13) has 107 clusters, very unevenly spread. Training videos per scene: 01: 83,
02: 15, 03: 6, 04: 20, 05: 66, 06: 30, 07: 8, 08: 49, 09: 10, 10: 11, 11: 10,
12: 15, 13: 7 (330). Scene 03 has only 6 training videos to split into bank and
calib, which matters for its calib count (D8, D9 eligibility).

`results/project_cost.csv` and `results/calibration_design.csv` used published
totals and an even 13-scene split; they should be re-run from the counted manifest.

### D19. Training and test video IDs use different formats

Training videos are `SS_NNN` (e.g. `01_068.avi`); test videos are `SS_NNNN`
(e.g. `01_0014`). The scene is the prefix before `_` in both, as `plan.md` assumed.
A raw-string assertion that no test video ID appears in `bank` or `calib`
therefore passes trivially. It is unknown whether the two numberings refer to the
same recordings, so comparing parsed (scene, number) pairs could raise false
alarms. The disjointness assertion should instead check provenance: every `bank`
and `calib` video comes from `training/videos/` and every test video from
`testing/frames/`, and each video appears in exactly one split. Decide when the
split code is written.

### D20. Training videos are a mix of 24 and 25 fps; test frames carry no fps

From `results/data_manifest_shanghaitech.csv`: 251 training videos at 24 fps and
79 at 25 fps, mixed within scenes 02, 04, 07, 09 and 10; scenes 03, 11 and 12 are
all 25 fps. All frames are 856x480 (test and train). Test footage is JPG frames,
so its frame rate is not recorded. The base config's `fps: 24` is therefore wrong
for 24% of training videos. Consequence: anything expressed in seconds (calib
spacing, W) must convert to frames using each training video's own fps; for test
frames an assumed rate is needed. The difference is 4%, too small to matter for
spacing or W at the precision they are chosen, but the assumption must be stated.
Not yet decided which rate to assume for test; candidates are 24 (the majority)
or the scene's majority training rate.

Input size: 856x480 has aspect 1.783; the planned 448x252 is 1.778, so no
meaningful distortion.

### D21. 50/50 split adopted in plan.md; scenes without enough calib samples are left out

The user chose the 50/50 bank/calib split (D8) because ShanghaiTech's per-scene
training footage is too short for 80/20. `plan.md` (Data section) and
`configs/_base_shanghaitech.yaml` now say 50/50. The threshold method is unchanged:
`plan.md` still names the binomial PAC threshold as primary; D9 (split-conformal) is
still not applied and remains the user's call.

**Exclusion rule (fixed before any corruption run; uses training footage only, no
test labels or scores):**

1. A scene is used for budget b only if its count of spaced calib samples m is at
   least the minimum needed to set the threshold for b with the method in use
   (PAC: 59 for 5%; split-conformal: 19 for 5%; see D9 for the other budgets). A
   scene can therefore be in for 5% or 10% and out for 1% or 2%.
2. Scene 13 has no test videos and enters no test metric (D18).
3. For the rolling correction (H3), a scene whose test stream is not well above the
   pre-registered window W is left out of H3 only, and stays in H1 and H2. W is
   fixed in `prereg.md` after the stream lengths are measured.
4. Excluded scenes stay in the clean results and are listed, with the reason, in the
   report. Rates are pooled across the included scenes (`plan.md` Metrics).

**Which scenes are out is not decided yet.** It depends on the per-scene spaced calib
counts, which come out of the split code (not written) and the chosen threshold
method. This entry will be updated with the list, and the counts that produced it,
once those are computed; no scene is named here because no count has been computed.
`results/project_cost.csv` still reflects the old 80/20 split and needs re-running.

### D22. Split-conformal is the only threshold method; PAC dropped

Resolves Q4. The user decided PAC is not needed: the study has two aims, (A) measure
how the realized escalation rate changes as footage is corrupted, and (B) find a
training-free correction that holds escalation within budget while keeping recall,
then test whether it carries over to other video domains (NWPU, `plan.md` step 7).
A single threshold that lands near the budget on clean footage answers both, so
deviations under corruption are easy to read.

Changes: `plan.md` Budget thresholds now names split-conformal as the only method
(code snippet replaced, delta and the PAC reference removed, minimum samples 19 for
5% and 99 for 1%). This supersedes D9's plan to keep PAC as a tested certificate
(H1b): H1b is dropped. D21's exclusion rule uses the split-conformal minimums.

Not changed, and still to review with the user: `instructions.md` still lists a
`binomial_threshold` unit test, and `src/thresholds.py` still contains that function
and its tests. They are harmless and are left in place; they could be deleted if the
user prefers no unused code. D11's paired-ratio form of the H1 and H3 criteria is a
separate question and is not decided here.

### D23. Operator's-view metrics added alongside the existing ones

At the user's request, `plan.md` Metrics gains three frame-level metrics for H1 and
H3: the share of all frames escalated, the share of escalated frames that contain
an event (precision), and the share of non-escalated frames that contain an event.
The existing metrics are kept and still decide the hypotheses: escalation rate on
normal frames only (the budget check) and event-level recall (the detection check).
Reason: the budget is a promise about normal frames, and the test footage is dense
with events, so the new metrics cannot be compared with the budget. They are
reported as the operator's view and decide nothing. They read labels, so they live
only in `src/metrics.py`.

### D24. Per-frame output file; video ID maps to a file by a fixed rule

`plan.md` gains a "Per-frame output" section: every scoring run saves one row per
scored test frame per condition (video_id, original frame_index, scene, condition,
score, per-budget threshold and escalated flag, provenance). Event labels are
deliberately not in it; `src/metrics.py` joins them in. The video ID maps to the
footage by rule, not lookup: test frames are
`data/shanghaitech/testing/frames/<video_id>/<frame_index:03d>.jpg`, training videos
`data/shanghaitech/training/videos/<video_id>.avi`. Implemented as `frame_file` and
`train_video_file` in `src/dataset_io.py`; a test confirms every video in
`results/data_manifest_shanghaitech.csv` resolves to a real file. Three digits is
enough because the longest test video has 3-digit frame numbers on disk (all 40,791
files are named `NNN.jpg`).

### D21 update: scenes left out, from the real split (`results/split_support_shanghaitech.csv`)

Split code: `src/splits.py`, `scripts/make_splits.py`, commit cab36c0. 168 bank and 162
calib videos, seed 0, no leakage. m is the number of spaced calib frames per scene.
The spacing is not final (D12 sets it from calib scores later), so the lists below
are for the plan's starting spacing of 3 s, with how they change at shorter gaps.
Minimums for a budget: 99 for 1%, 49 for 2%, 19 for 5%, 9 for 10%.

Out at 3 s spacing (m in brackets):

| Scene | m | Left out for |
| --- | --- | --- |
| 03 | 15 | 1%, 2%, 5% (only 10% works) |
| 07 | 23 | 1%, 2% |
| 02 | 50 | 1% |
| 09 | 71 | 1% |
| 10 | 62 | 1% |
| 11 | 62 | 1% |
| 13 | 25 | no test videos; out of everything (D18) |

In for every budget at 3 s: scenes 01, 04, 05, 06, 08 and 12. Scene 12 is on the
edge (m = 99, exactly the minimum for 1%).

At 2 s spacing the scenes still limited are 02, 10 and 11 (out for 1%), 03 and 07
(out for 1% and 2%), and 13 (out for 1% and 2%); scene 09 joins the full set. At 1 s,
only 03 (1% and 2%), 07 (1%) and 13 (1%) remain limited. So the 1% budget is the one
that costs scenes. Scene 03 cannot support 5% at 3 s (m = 15, needs 19) but can at
2 s (m = 22).

Which calib videos a scene gets is random (seeded), so m for small scenes could shift
with a different seed; the split seed is fixed at 0 and not tuned.

Also noted for the H3 window decision (plan.md step 2): test streams are very short
for scenes 09 and 11 (361 and 337 frames, about 15 s at an assumed 24 fps).

### D25. Disk plan for feature extraction: calib half keeps scores only

User chose "save scores only" on 2026-10-07. Sampled frames and cost under the 50/50
split at 0.163 s per frame (CPU, 4 threads): bank every 8th frame 17,752 frames (7.3
GiB); calib every 4th frame 33,382 frames; clean test every 4th frame 10,278 frames
(4.2 GiB). Caching everything would be 25.3 GiB with 35 GB free. Instead the bank and
test features are cached (about 11.6 GiB) and the calib half is extracted, scored
against its scene's bank, and only the scores kept. Consequence: if the scoring
settings change (k, smoothing, top-1% mean, 3x3 neighbourhood), the calib half has
to be re-extracted (about 1.5 h). Scene 13 is skipped (no test videos, D18).
Calib is sampled every 4th frame, the same as test, so that the smoothing window
spans the same stretch of time in both.

### D26. Scoring details the plan left open

- **Smoothing is trailing, within one video:** the mean of the last 3 sampled frames
  (fewer at a video's start). It uses no future frames, so it could run on a live
  stream, and it never crosses a video boundary. `plan.md` said only "moving average
  over 3 sampled frames".
- **Calib frames are rounded through float16 before scoring**, because test frames are
  scored from the float16 cache and the two should be treated alike.
- **Preprocessing:** frames are resized 856x480 to 448x252 with area interpolation and
  normalized with the ImageNet mean and standard deviation; features are computed in
  float32 and L2-normalized.
- **Frame score** is the largest patch distance in the frame; the patch distance is
  cosine distance to the nearest bank patch from the same grid position (k = 1).
- **Batch size 1 for extraction**, the fastest per frame in `results/bench_backbone.csv`.

### D27. Clean scoring details; evaluation conventions

- **Calib spacing for thresholds:** every `ceil(fps * 3 s / 4)`-th stride-4 sampled frame of each
  calib video, from its first sampled frame (18 at 24 fps, 19 at 25 fps), on the SMOOTHED calib
  scores (the screener's output). m per scene is counted from this, not from D21's projection;
  eligibility per budget follows `m >= 1/alpha - 1` and matches D21's list of scenes left out.
- **Events** come from full-resolution labels; an event with no stride-4 sampled frame cannot be
  caught or missed, so it is excluded from recall and counted (6 of 194 events).
  plan.md's "about 130 test events" is out of date: the dataset's labels give 194 events.
- Within-video AUC is the unweighted mean over videos containing both classes (105 of 107).

### D28. Finding: clean S2 does not hold its budget; test and train camera views differ

Result (`results/clean_metrics_shanghaitech.csv`, commit-stamped): at a 5% budget, clean
escalation on normal test frames is 60.5% pooled (CI 50.1 to 70.7, 11 scenes), budget error
+55 points; scenes 05, 07, 12 escalate on 100% of normal frames. Pooled micro AUC 0.552,
within-video mean 0.697. Shuffled-score AUC 0.497 (sanity check passes).
Investigation (no labels used for the score comparison; image inspection of one train and one
test frame in scenes 05 and 07 only): both paths convert BGR to RGB identically; test score
quantiles in scenes 04, 05, 07, 12 sit almost entirely above calib scores (scene 07 test 5th
percentile 0.91 vs calib max about 0.62); the test camera view is visibly shifted/zoomed
relative to the training view in the two scenes inspected. S2 matches patches at the SAME grid
position, so a viewpoint shift makes nearly every patch novel. Scenes 03, 11, 02 (median
test/calib ratio 1.03 to 1.19) are the closest to calibrated. This is not yet confirmed for
all scenes. No method change made (instructions.md); how to proceed is the user's decision.

### D28 update: label-free diagnostics (`scripts/diagnose_shift.py`, commit-stamped CSVs `results/diag_*.csv`)

Frame counts are small (40 test frames and 15 to 40 calib frames per scene), so read ratios of medians, not exact values.
- **JPEG vs AVI codec: ruled out.** Re-encoding calib frames at quality 95 (test files are about q95) or 75 changes the
  median score by 0.95 to 1.08x in every scene tested.
- **Position-free matching does not remove the shift.** Test/calib median ratio, same-position -> position-free:
  scene 04 1.71 -> 2.21, 05 2.55 -> 2.13, 07 2.28 -> 2.35, 12 2.36 -> 2.05; control scene 03 1.18 -> 1.02.
  So the shift is not a pure translation of the same content; test frames contain patch content absent from the bank
  at any position (zoom, different part of the scene, or other appearance change).
- **View alignment (median image, bank vs test; control bank vs calib shifts are 0.0 to 0.5 px of 856):**
  scenes 05, 07, 12 are far off (shift 121, 164, 132 px; NCC 0.34, 0.19, 0.73); 04 moderately (12.6 px, NCC 0.83);
  01 slightly (2 px, NCC 0.83); 02, 03, 06, 08, 09, 10, 11 aligned (NCC 0.93 or higher).
- **Link to clean escalation at 5%:** misaligned scenes 05, 07, 12 escalate on 100% of normal frames, 04 on 81%, 01 on 37%.
  Aligned scenes 02, 09, 10, 11 are at 0 to 2%, 06 at 10%. **Scene 08 is the exception:** aligned view (NCC 0.95)
  but 54% escalation and a 2.3x median ratio, so a viewpoint shift does not explain everything. Cause unknown.
