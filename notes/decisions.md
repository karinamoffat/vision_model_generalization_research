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
