# Log

Dated entry per session so each new Claude Code session picks up where the last
one stopped. Read the latest entries at session start. Newest last.

---

## 2026-09-30 — Session 1: repo scaffold, verification backbone, cost projection

**Ran:** environment setup, `pytest -q`, `scripts/bench_backbone.py`,
`scripts/project_cost.py`. No dataset involved; nothing downloaded.

**What exists now**

- `.venv` on Python 3.12.6, CPU-only torch 2.14.0. `requirements.txt` pinned.
  `pip install -e . --no-deps` so `src` imports from scripts and tests.
- `src/thresholds.py` — `binomial_threshold`, `quantile_threshold`,
  `min_calib_samples`. No label argument anywhere in the module.
- `src/metrics.py` — the only label-reading module: `roc_auc` (independent
  implementation), `escalation_rate`, `budget_error`, `extract_events`,
  `event_recall`, `detection_delay`.
- `src/config.py` — config loading, cache-scoped `config_hash`, `set_seed`,
  `git_commit` (refuses a dirty tree when asked), `provenance`.
- `configs/_base_shanghaitech.yaml` — draft, values unverified against real data.

**Verified**

- `pytest -q`: 30 passed. Covers every acceptance criterion in `instructions.md`:
  38 calib scores above threshold at m = 1000, alpha = delta = 0.05 (exactly 38,
  and k is the largest certifiable choice); raises below m = 59; AUC matches
  `sklearn.metrics.roc_auc_score` including under heavy ties; shuffled scores give
  AUC 0.5 within 0.02 on 20k samples; escalation rate invariant to how many
  anomalous frames are present; contiguous runs become one event each, including
  at sequence boundaries.
- Also simulated the binomial guarantee itself: over 300 trials of fresh i.i.d.
  data, the realized false-alarm rate exceeded alpha in under delta + 3% of trials.
- Feature-cache determinism, corruption severity-0 pass-through, and split
  disjointness are NOT yet tested: no extraction, corruption or split code exists.

**Results**

- `results/bench_backbone.csv` — DINOv2 ViT-S/14, 448x252, CPU, 4 threads:
  **0.163 s/frame** at batch 1 (6.1 fps); batch 4 and 8 are slower per frame
  (0.238 / 0.273), so batching does not help on 4 CPU threads. 576 patches x 384
  dims = 432 KB/frame in float16, matching `plan.md`'s ~440 KB estimate.
- `results/project_cost.csv` — projection from that measurement against published
  ShanghaiTech counts (unverified): bank 1.2 h, clean test 0.5 h, and the full
  6 x 5 corruption grid **14.6 h and 132 GiB** if corrupted features are cached.
  Total 16.4 h / 148 GiB against ~39 GB free on C:.

**Outcome:** scaffold and verification backbone are in place and green. Two
blocking scope questions found before any data was touched (see below and
`notes/decisions.md` Q1-Q3).

**Next step:** get the user's answers on the calibration-budget conflict and the
corruption-grid scope, then `prereg.md`, then `plan.md` step 1. Do not start step 4
before `prereg.md` is committed.

**Blocking question found this session (numbers computed, see above):** `plan.md`
asks for budgets {1, 2, 5, 10}% with per-scene thresholds, 20% of training video as
`calib`, and >= 3 s spacing between calib frames. Those four choices are mutually
infeasible. At 3 s spacing, 20% calib over 13 scenes gives about **59 spaced frames
per scene**, and `binomial_threshold` needs m >= 299 to certify 1%, 149 for 2%, 59
for 5%, 29 for 10%. Only the 10% budget is comfortably reachable; 5% sits exactly
on the boundary; 1% and 2% are unreachable. Per-scene counts will also be uneven,
so some scenes will be worse than the average. This must be settled before
`prereg.md` is committed, since `prereg.md` is immutable after commit.

---

## 2026-09-30 — Session 1 (cont.): calibration redesign after expert review

**Ran:** `pytest -q` (37 passed), `scripts/calibration_design.py`. Still no dataset;
nothing downloaded.

**What changed**

External expert review of the calibration problem, verified against code before
adoption. Full reasoning in `notes/decisions.md` D8-D15. The four substantive moves:

1. **Calib split 20% -> 50%** (m ~ 58 -> ~146 spaced samples per scene). Cross-fitting
   and extra footage both considered and rejected, with reasons in D8.
2. **Primary threshold changed** from the binomial PAC threshold to the standard
   split-conformal quantile (the ceil((1-alpha)(m+1))-th smallest calib score). This
   deviates from `plan.md`, which still names PAC as primary — see Q4.
3. **PAC threshold reframed as an object of study** (H1b): its promise is that at
   most a delta fraction of calibration sets exceed alpha, so it is tested as a
   violation rate across (scene x corruption x severity) cells, clean vs corrupted.
4. **H1/H3 criteria will be paired clean-vs-corrupted ratios**, not absolute
   distances from nominal budget. The old "within 5 +/- 1.5%" criterion was
   unreachable at any attainable m.

**Verified**

- `binomial_threshold` docstring corrected to say PAC rather than implying an
  unconditional guarantee. New: `split_conformal_threshold`,
  `min_calib_samples_marginal`, `n_above`, `realized_rate_beta`.
- 7 new tests (37 total, all passing): split-conformal is looser than PAC and its
  marginal coverage holds on average without being needlessly conservative;
  m_min = {1%: 99, 2%: 49, 5%: 19, 10%: 9} and it raises below those; the Beta
  closed form matches simulation at four (m, k) pairs; and it is distribution-free
  across lognormal, Pareto and uniform scores.
- Independently reproduced every quantitative claim in the expert's review before
  adopting it: Beta(k+1, m-k) reproduces simulation to 3 decimal places, the quoted
  2.04% / 0.76-3.60% (PAC, m=146) and 4.76% / 2.69-7.10% (marginal, m=146, 5%) match
  to 4 decimals, and the m_min figures are exact.

**Results**

- `results/calibration_design.csv` — per-budget eligibility and expected clean
  escalation for both threshold methods at 3/2/1 s spacing, from the Beta closed
  form (exact; no seed). Headline: at m = 146 the marginal threshold makes **all
  four budgets eligible** with conservatism 0.68-0.95x of nominal, where the PAC
  threshold is ineligible at 1% and 2% and runs at 0.41-0.61x where it is eligible.

**Superseded:** the Monte-Carlo clean-escalation figures quoted earlier this session
are replaced by the closed form. Same values, but exact.

**Next step:** four constants need the user's decision before `prereg.md` can be
drafted (Q3), plus the `plan.md` amendment (Q4) and the still-open scope and download
questions (Q1, Q2). `prereg.md` is committed at `plan.md` step 3, after the clean
runs — not yet. Do not start step 4 before it exists.

---

## 2026-10-07 — Session 2: ShanghaiTech download and selective extraction

**What ran**

- User downloaded the OneDrive share in the browser to `data/raw/splits.zip`
  (6.5 GiB; split `shanghaitech.tar.gz` parts .aa-.ag + readme). Anonymous API
  access to the share returned 401, so a scripted download was not possible (D16).
- Full archive listing, streamed, nothing written: `logs/list_shanghaitech_tar.log`.
  22.14 GiB uncompressed; 15.61 GiB of it is `test_pixel_mask/`, not needed (D17).
  Only 12 of 13 scenes have test videos; 09 and 11 have one each (D18). Train and
  test IDs use different formats (D19).
- Added `src/dataset_io.py`, `scripts/extract_shanghaitech.py`,
  `configs/extract_shanghaitech.yaml`, 8 synthetic tests (45/45 pass). Commit d450dcc.
- Extraction: completed in 268 s. Per-part SHA-256 in
  `results/data_parts_shanghaitech.csv` (commit recorded as d450dcc-dirty: the
  user's uncommitted plan.md / instructions.md edits were in the tree).
  On disk: 107 test frame dirs, 107 frame masks, 330 training videos.

**Not finished**

- Verification was **stopped by Claude Code for low system memory** partway through
  the test-frame checks (it reads 40,791 fresh JPGs at ~5.7 MB/s). No manifest was
  written; `results/data_manifest_shanghaitech.csv` does not exist. Counts above
  are directory listings only, not the full verification.

**Next step**

- When the user agrees, rerun `python scripts/extract_shanghaitech.py --config
  configs/extract_shanghaitech.yaml`. It sees the targets exist, skips extraction,
  and runs verification only. Expect it to be slow on the first read of the JPGs.
- Then: set `fps` in `_base_shanghaitech.yaml` from the manifest, re-run the cost
  and calibration-design projections on counted per-scene numbers (D18), and resolve
  the plan.md vs D8/D9/D11/D12 conflicts with the user before writing split code.

### 2026-10-07 (cont.) — verification rerun

- Reran `scripts/extract_shanghaitech.py` at the user's request (extraction skipped,
  verification only); `logs/verify_shanghaitech.log`, exit 0. All checks passed:
  107 test videos / 40,791 frames, numbering gap-free, every label length equals
  its frame count (header only), all frames decode at 856x480; 330 training
  videos / 274,515 frames decode at 856x480.
- Manifest: `results/data_manifest_shanghaitech.csv` (437 rows, commit
  7946105-dirty because of the user's uncommitted plan.md / instructions.md edits).
- Finding: training videos are 24 or 25 fps, mixed within scenes (D20).
- Finding: test streams are very short for some scenes (scenes 09 and 11 have
  under 400 frames each). This constrains W at plan step 2; not acted on yet.
- Next: re-run the cost and calibration-design projections on counted per-scene
  numbers; settle the plan.md vs D8/D9/D11/D12 conflicts with the user.

---

## 2026-10-07 — Session 2 (cont.): 50/50 split and split-conformal adopted; PAC deleted

- User decisions: 50/50 bank/calib split (D8, D21); split-conformal is the only
  threshold method, PAC dropped (D22). The study aims are (A) how realized
  escalation changes under corruption and (B) a correction that holds the budget
  with strong recall, then a check that it carries to other domains (NWPU).
- Code: deleted `binomial_threshold`, `min_calib_samples` and their tests; PAC removed
  from `scripts/calibration_design.py` and its config. `plan.md`, `instructions.md`
  and the configs now say 50/50 and split-conformal. 40/40 tests pass. Commits
  c90447f and 841dbf1.
- Regenerated `results/calibration_design.csv` (split-conformal only, clean commit
  841dbf1). The m values in it are still projected from PUBLISHED totals divided
  evenly over 13 scenes, not counted from the manifest; the config comment saying
  the dataset is not downloaded is out of date.
- Open: which scenes are excluded (D21) needs the per-scene spaced calib counts
  from the split code, which is not written. H1 and H3 criteria are still absolute
  numbers in plan.md; D11 (paired ratios) is undecided.
- Next: write the split code (bank/calib by video, 50/50, seeded; provenance-based
  disjointness assertion from D19), print the per-scene spaced calib counts, and
  record the excluded scenes in D21.

### 2026-10-07 (cont.) — split code

- Wrote `src/splits.py`, `scripts/make_splits.py`, `configs/make_splits.yaml`, 9 tests
  (51/51 pass). Commit cab36c0. Ran on the verified manifest (no labels or scores):
  `results/splits_shanghaitech.csv` (per-video split) and
  `results/split_support_shanghaitech.csv` (per-scene m, eligibility, test sizes).
  168 bank / 162 calib videos, no leakage between bank, calib and test.
- Scenes left out per budget are recorded in D21 (update). At 3 s spacing: 03 (1, 2,
  5%), 07 (1, 2%), 02, 09, 10, 11 (1%), 13 (no test videos).
- User decisions this session: use the dataset's own event labels as they are, no
  label audit.
- Next: extract DINOv2 features for bank, calib and clean test (plan step 1). Needs
  `src/features.py` and a config. Before running anything long, check the time
  and disk with the user (CPU only; about 16 GiB of cache projected under 80/20, to
  be re-projected under 50/50).

### 2026-10-07 (cont.) — scene 09 fresh-extraction smoke test

- `configs/extract_features_smoke.yaml` (scene 09), run twice: once on the existing cache
  (all hits) and once with scene 09's feature and calib-score caches moved aside, so
  everything was recomputed (8.1 min, CPU; `logs/extract_features_smoke_fresh.log`).
- Fresh output vs originals: 18 feature files identical in shape, dtype and values (max abs
  diff 0, CPU is deterministic); 1282 calib scores identical. `pytest -q`: 61 pass.
- Not covered: no clean escalation rate or AUC yet (metrics script not written).
- Next: user to approve the full-extraction time/disk projection under 50/50.

### 2026-10-08 — full clean extraction complete (plan step 1, features)

- `scripts/extract_features.py --config configs/extract_features.yaml`, launched 17:01 on
  2026-10-07 at commit 6499e8d (clean tree), finished 23:53: 411.7 min wall, including a
  ~56 min pause when the laptop slept (not compute). Log `logs/extract_features.log`:
  no errors or tracebacks.
- Output `results/calib_scores_shanghaitech.csv`: 32,971 rows, 159 calib videos (all
  expected, none extra; scene 13's 3 are out of scope), no NaN or negative scores.
- Cache: 164 bank videos (s8) and 107 test videos (s4) all present, none missing or
  extra; 10,278 sampled test frames with the expected stride-4 counts; patch shape
  (n, 576, 384); no test video ID in bank or calib. Cache 12 GB, 19 GB disk free.
- Not yet done: clean test scoring, thresholds, AUC, budget error (needs `src/metrics.py`
  and a scoring script).
- Next: write `src/metrics.py` and the clean scoring script (tests first), then plan step 2
  (stream lengths, W, c, `prereg.md`).

### 2026-10-08 (cont.) — plan step 1: clean scoring and evaluation; budget does NOT hold on clean

- Code: `scripts/score_clean.py` (no labels), `scripts/evaluate_clean.py`, helpers in
  `src/metrics.py` (labels read only there), `src/thresholds.spaced_sample_indices`,
  `src/screen.score_cached`, 10 new tests (71 pass). Smoke on scene 09 first, then full
  (6.8 min). Results: `results/clean_scores_shanghaitech.csv` (10,278 frames),
  `clean_thresholds_`, `clean_metrics_`, `clean_auc_shanghaitech.csv`.
- Outcome: clean escalation at 5% is 60.5% on normal frames (budget error +55 points);
  pooled AUC 0.552, within-video 0.697; shuffled AUC 0.497. Cause under investigation, see
  D28: test camera view differs from the training view (checked in scenes 05, 07).
- Next: user decision on how to handle the viewpoint shift before step 2 (prereg.md).

### 2026-10-13 — label-free shift diagnostics (D28 update)

- `scripts/diagnose_shift.py --config configs/diagnose_shift.yaml` (12.8 min; log `logs/diagnose_shift.log`):
  results `results/diag_shift_scores.csv`, `diag_shift_summary.csv`, `diag_view_shift.csv`.
- Outcome: codec ruled out; viewpoint/framing shift explains scenes 04, 05, 07, 12 (and part of 01), but it is
  not a pure translation (position-free matching does not fix it) and scene 08 is unexplained.
- Next: user decision on how to proceed (see D28 options).

### 2026-10-16 — decisions.md cleaned and updated

- Rewrote `notes/decisions.md` as current state only: topic sections, open questions Q-A to Q-D,
  and a "Withdrawn / superseded" list (D9, D11, D12, D14, D15, old Q1 to Q4). Removed stale
  statements (PAC as primary, split code not written, projected m = 146, scenes left out not
  decided, open fps items). Facts re-checked against `results/*.csv`, `configs/`, `src/` and
  `pytest -q -p no:warnings` (71 pass).
- Corrected D28: scenes 03, 11, 02 were called "closest to calibrated" from the median score
  ratio; per-scene normal-frame escalation shows they under-escalate (scene 03: 0.8% at 10%).
- Not changed: `prereg.md` still does not exist; `project_cost.csv` and `calibration_design.csv`
  remain stale projections (flagged in Q-B and D8).
- Next: user decision on Q-A (viewpoint shift) before plan step 2.
