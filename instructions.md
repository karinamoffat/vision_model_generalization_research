# Instructions for Claude Code

Independent research study: does a normal-only, patch-level DINOv2 kNN video anomaly screener keep its calibrated escalation budget under covariate shift, and does a simple training-free correction restore it? Deliverable is a reproducible repo plus a 4 to 6 page technical report.

- Plan, hypotheses, method, and experiment order: @plan.md
- Prior work, what to reuse, and claim boundaries: @notes/lit.md
- Once it exists, `prereg.md` is binding. Read it before any corruption experiment.

## IMPORTANT: non-negotiables

- **Test labels are read only inside `src/metrics.py`.** Never use test data or anomaly labels to set thresholds, pick hyperparameters, or choose variants. Tune on `calib` only. Test video IDs and durations may be read (needed to choose W); test labels and scores may not.
- **Never report a number you did not compute.** Every figure in notes, logs, or the report must come from a results CSV produced by committed code. No estimates, no placeholders presented as results.
- **Do not run corruption experiments until `prereg.md` is committed.** Never edit it after commit; record deviations in `notes/decisions.md` with the reason.
- **No training in the screener or the correction.** Backbone stays frozen; screener and correction are arithmetic on features and scores. Training is allowed for the H4 supervised baseline.
- **Public data and open models only.** No private IP. Ask before downloading any dataset (research-only licences).
- **Never call a component novel.** The contribution is the measurement under shift.
- **Ask before** scope changes, new datasets, adding a VLM or any model, or any run expected to exceed 1 hour or 50 GB of disk.

## Environment

- One virtualenv at `.venv`; dependencies pinned in `requirements.txt`. Add a package only when needed and pin it in the same commit.
- Every experiment runs as `python scripts/<step>.py --config configs/<name>.yaml`. No hardcoded paths or parameters in `src/`.
- Tests: `pytest -q`. Run before every commit that touches `src/`.

## Workflow for each task

1. **Plan first** for anything beyond a small edit: state which plan step and hypothesis it serves, files to touch, and how you will verify it.
2. **Small before full:** run on one scene and a few videos before the full dataset.
3. **Verify** (next section) before reporting anything.
4. **Commit** small, working changes. Never launch an experiment from a dirty tree; results CSVs must record the commit hash, config hash, and seed.
5. **Log** a dated entry in `notes/log.md`: what ran, result file path, one-line outcome, next step. This is the handoff between sessions; read its latest entries at session start.

## Verification (highest priority)

Unit tests on synthetic data, written before first use:

- `split_conformal_threshold`: for m = 1000 scores at alpha = 0.05, about 5% (49 of 1000) remain above the threshold; raises for m < 19.
- Event extraction: contiguous anomalous frame runs become one event each.
- Escalation rate counts **normal** test frames only.
- AUC matches `sklearn.metrics.roc_auc_score`.

Sanity checks on real runs:

- Randomly shuffled scores give AUC near 0.5.
- Report clean-footage budget error (realized escalation on normal frames minus budget) as the baseline for H1. If it is far from budget, investigate before continuing, but do not assume a bug or change the method to force it on target; it may be a real finding.
- The same frame extracted twice gives features equal within a small tolerance (e.g. `np.allclose(a, b, atol=1e-3)`); float16 GPU arithmetic is not bit-exact.
- Corruption severity 0 must pass frames through the corruption wrapper unchanged (assert pixel equality on the frame itself), and the resulting scores must match clean scores within the same tolerance as above.
- No test video ID appears in `bank` or `calib` (assert in code).

When results come back:

- Open and inspect every figure you generate; describe what it shows before drawing conclusions.
- If a result is surprisingly good or bad, look for a bug before interpreting it.
- Report negative and null results plainly. A hypothesis failing is a finding.

## Code conventions

- Config-driven, seeded, deterministic.
- Clean features cached as float16 `.npy` keyed by config hash; compute in float32. Never recompute a valid cache. Corrupted test footage stores scores only, per plan.md.
- Small typed functions in `src/`; scripts only orchestrate. Notebooks, if any, go in `notebooks/` for exploration and never produce reported results.
- Figures are generated from results CSVs by script, never edited by hand.

## Context hygiene

- Never print or read feature arrays, videos, or large CSVs into context. Inspect shapes, dtypes, and summary statistics.
- Run long jobs in the background with output to `logs/`; check with `tail`.

## When you finish a task, report

What changed, what was verified and how, results with file paths, and any open question or judgment call (also logged in `notes/decisions.md`).
