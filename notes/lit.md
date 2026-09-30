# Literature Notes

What each paper means for this study: what to reuse, what differs, and where it constrains our claims. Our study: patch-level frozen-DINOv2 kNN screener on fixed-camera video, normal-only calibrated escalation budgets, measured under controlled covariate shift (H1 to H3 in `plan.md`).

## Positioning in one line

Prior work covers cross-scene transfer (audit paper), corruption robustness measured only by AUC with trained models (Leroux), and certified false-alarm thresholds on static images without shift (calibration paper). None measures whether a normal-calibrated escalation budget holds under within-camera covariate shift in video. That gap is ours.

---

## 1. Benchmark AUC Is Not Deployable Reliability (arXiv 2606.29506, June 2026)

_Summarized from excerpts; full text not yet read. Read in full before finalizing the report's related work._

- **Setup:** frame-level nearest-neighbour and Mahalanobis (PaDiM) detectors on four frozen backbones; UCSD Ped1, Ped2, CUHK Avenue. Frames scored against a memory of normal embeddings, framed explicitly as OOD reasoning.
- **Results:** mean same-dataset frame AUC about 0.71 (NN); cross-dataset about 0.50 (chance). At a threshold catching 90% of anomalous frames, median false alarms are tens of thousands per hour. Same-dataset AUC correlates (r = 0.68) with each test set's anomalous-frame fraction.
- **Differs from us:** shift is between cameras, ours is within a camera; frame-level, ours is patch-level; operating point set from anomaly recall (uses labels), ours from normal footage only; no corruptions; no ShanghaiTech or NWPU (as far as the excerpts show).
- **Use:** cite as the main motivation that benchmark AUC is not deployable reliability. Expect our S1 (whole-frame) to be weak, consistent with their ~0.71.

## 2. AnomalyDINO (arXiv 2405.14529, WACV 2025)

- **Setup:** DINOv2 patch features of normal images in a memory bank; each test patch scored by cosine distance to its nearest normal patch; training-free. Industrial images (MVTec-AD, VisA), few-shot. Code: https://github.com/dammsi/AnomalyDINO
- **Reuse:**
  - Cosine distance, nearest neighbour.
  - Image score = mean of the top 1% patch distances (tail value at risk). Implement as an option alongside plain max.
  - ViT-S default; 448 and 672 input resolutions give similar detection, higher resolution helps localization. Supports our 448-wide input.
- **Differs from us:** static images, no temporal signal, no thresholds or budgets. Targets low-level defects, not semantic anomalies.
- **Use:** cite as the image-domain origin of our S2 scoring. Our work extends it to video, semantic anomalies, and budgeted operation.

## 3. Kart and Cohen, Approaches Toward Physical and General Video AD (arXiv 2112.07661, 2021)

- **Setup:** frame features from pretrained image or video networks, pooled over a video or temporal window, scored by kNN distance to normal training videos. Introduces PHANTOM (physical/mechanical anomalies).
- **Key result:** on UCSD, pooled kNN reaches only 52.6 AUC (Ped1) and 75.0 (Ped2), far below surveillance-specific methods. Authors conclude pooled pretrained features are poorly suited to surveillance.
- **Use:** independent evidence that global or pooled features lose the spatial detail surveillance anomalies need; justifies the S1 to S2 step. Do not cite it as showing kNN beats state of the art on video; it does not.

## 4. Leroux et al., Multi-Branch Networks for VAD in Adverse Lighting and Weather (WACV 2022)

- **Setup:** trained model with learned background subtraction and multiple branches for day/night and sun/rain. Evaluated on a synthetically corrupted CUHK Avenue.
- **Corruption protocol (reference for ours):** brightness scaled 1.0 down to 0.2; rain from the Automold toolkit (https://github.com/UjjwalSaxena/Automold--Road-Augmentation-Library), heavy and torrential, with drop slant and position randomized per frame. Frame AUC with 95% CI over 4 runs.
- **Findings relevant to us:**
  - Real-world deployment: most false positives were night frames with reflections on wet ground. Qualitative evidence for H1; they never measure thresholds or escalation rates.
  - Some baselines keep fairly stable AUC across rain levels while others drop. AUC alone cannot show budget breakage, since a uniform shift raises normal and anomalous scores together. Supports H2's framing.
  - They argue a fixed-window average background is noisy if the window is short and stale if long under changing brightness. This is our rolling-window trade-off in the pixel domain; cite it when motivating the window sweep.
- **Differs from us:** trained (sees brightness 0.7 and heavy rain during training), AUC-only, no budgets, Avenue only.

## 5. Distribution-Free False-Alarm Calibration for Industrial AD (arXiv 2608.15090, Aug 2026)

- **Setup:** fixed feature-based detectors, including DINOv2 ViT-S/14 patch memory with cosine distance and top-1% mean scoring. Threshold chosen as an order statistic of normal calibration scores via a binomial calculation.
- **Guarantee:** false-alarm rate <= alpha with probability >= 1 - delta, assuming independent calibration samples from a fixed normal distribution. Authors state it does not extend to batch dependence or domain shift.
- **Use:** our primary threshold method (implemented in `plan.md`). Its stated limitation is our research question: we measure how the guarantee fails under covariate shift and temporal dependence in video. Also the reason calib frames are spaced apart.

## 6. Auditing Frame-Level AUC in Weakly Supervised VAD (arXiv 2608.11985, Aug 2026)

- **Finding:** pooled frame AUC credits models for separating whole videos or recording sources rather than localizing events within a video; within-video AUC is a stricter reading. Also finds models separate normal videos by recording properties such as resolution and color encoding.
- **Use:** report within-video (or per-scene) AUC next to pooled micro AUC. Corruptions change recording properties, so pooled AUC under corruption may partly reflect scene or condition separation rather than event detection.

---

## Not in the plan yet (future work)

- **Adaptive conformal inference** (Gibbs and Candès, NeurIPS 2021): closed-loop adjustment of the threshold to hold a target error rate under shift. The expected principled baseline for H3. Caveat to test: real anomalies count as escalations, so it may suppress detection during event bursts.
