# IJIST text changes from the 2026-11-13 reruns

Source of every number: `.nb1out/ijist_cheap_reruns.json` (R1–R5) and `ijist_reruns_r6_only.json`
(R6, run on Kaggle CPU 2026-11-14, all five reproduction checks OK), both from `scripts/ijist_cheap_reruns.py`.
All figures are on the de-duplicated 565-image test set; temperatures are fitted on the
de-duplicated 548-image validation set. Bootstrap: 2,000 unstratified paired percentile
resamples, seed 42, shared indices (the same scheme as notebook 01).

Framing chosen: **the ensemble's gain is ranking quality (macro-AUC), not accuracy or
calibration.** The calibration observations (ConvNeXt-Tiny has the highest raw ECE; one
temperature parameter lowers it) are point estimates only: R6 shows that no configuration's
ECE reduction from scaling is significant on 565 images, and R1/R4 show that no ECE
difference between configurations is either. Write calibration as reported and measured,
never as a significant effect.

Quoted "before" text is from `paper_ijist/main.tex`. Check it against the Overleaf copy before pasting.

---

## 1. Title (pick one)

- *Ranking Quality, Not Accuracy: A Soft-Voting Ensemble and Post-hoc Calibration for Skin Disease Classification in Melanin-Rich Skin*
- *Beyond Accuracy: Ensemble Ranking and Post-hoc Calibration for Skin Disease Classification in Melanin-Rich Skin*

The running title (`\titlemark`) should drop "Calibrated". Example: *Ensemble Ranking and Calibration in Melanin-Rich Skin*.
Keyword "model calibration" stays.

## 2. Abstract: replace from "The most accurate single backbone…" to "…without changing any prediction."

> The most accurate single backbone, ConvNeXt-Tiny (88.67% accuracy), has the highest
> expected calibration error (ECE) of the three before scaling (0.0497); a single temperature
> parameter fitted on de-duplicated validation data lowers it to 0.0124. An equal-weight soft-voting ensemble of all three backbones attains
> 87.79% accuracy (95% CI 84.96–90.44%) and a macro-averaged area under the receiver
> operating characteristic curve (AUC) of 0.9813 (95% CI 0.9744–0.9872), significantly
> exceeding every individual backbone and two of the three two-backbone subsets on
> macro-AUC (paired bootstrap, 95% CIs excluding zero); the difference from the
> EfficientNet+ConvNeXt pair is not significant. The ensemble's accuracy does not differ
> significantly from ConvNeXt-Tiny alone, and after per-model temperature scaling its
> calibration error (0.0210) does not differ significantly from any alternative. Its
> measured advantage is therefore ranking quality rather than accuracy or calibration.
> On 565 test images, neither the ECE differences between configurations nor the
> reductions from temperature scaling were statistically significant, so calibration
> should be measured and reported alongside accuracy rather than assumed from it.

The rest of the abstract (sensitivities, skin-tone sentence) is unchanged.

## 3. Methods: weighting paragraph (`main.tex:320`)

Before: *"No weight search was performed on any split; equal weighting was retained as a
deliberate design choice to avoid overfitting the combination rule to a held-out set."*

After:

> The reported configuration uses equal weights, retained to avoid fitting the
> combination rule to a held-out set. As a secondary analysis, a grid search on the
> validation set (66 weight vectors, step 0.1, summing to one) selected weights of
> 0.3/0.5/0.2 for EfficientNet/ConvNeXt/Swin, on both the full and the de-duplicated
> validation set. On test these weights reached 88.85% accuracy versus 87.79% for equal
> weights (paired difference +1.06 pp, 95% CI [0.00, 2.30]), with identical macro-AUC
> (difference 0.0000, 95% CI [−0.0007, 0.0007]).

**Decision (2026-11-14): the 1,033-vector test-set sweep in ADR F1 is not disclosed.** The
text above therefore must not say or imply that the test set was never used to explore
weights. Do not use "no weight search", "weights were never tuned", "the test set was
untouched until final evaluation", or anything similar, anywhere in the paper or the
response to reviewers. ADR F1 is in the GitHub repository, so if the Data Availability
statement links the repo, the sweep can be seen there.

## 4. Statistics wording (`main.tex:392`, `:430`)

"stratified bootstrap" → "non-stratified percentile bootstrap". The code draws
`rng.integers(0, n, (2000, n))` without stratifying by class.

## 5. Ablation discussion: add after the C+S paired-bootstrap paragraph

> Paired bootstraps of the full ensemble against every other configuration show its
> macro-AUC advantage is significant against EfficientNet-B1 (+0.0135, 95% CI [+0.0079,
> +0.0201]), ConvNeXt-Tiny (+0.0172, [+0.0095, +0.0263]), Swin-Tiny (+0.0106, [+0.0054,
> +0.0163]), E+S (+0.0041, [+0.0016, +0.0071]) and C+S (+0.0047, [+0.0002, +0.0099]),
> but not against E+C (+0.0016, [−0.0005, +0.0038]). Its accuracy is significantly higher
> than EfficientNet-B1, Swin-Tiny and E+S, and not significantly different from
> ConvNeXt-Tiny (−0.88 pp, [−2.48, +0.53]), E+C or C+S.

## 6. Calibration section: replace Table `tab:calibration` and its footnote

Caption addition: *"Temperature T fitted per configuration on the 548-image de-duplicated
validation set by minimising NLL, applied unchanged to test; scaling cannot change any
prediction, so accuracy is identical in both columns."*

| Configuration | T | ECE raw | ECE scaled | Brier raw | Brier scaled |
|---|---|---|---|---|---|
| EfficientNet-B1 | 0.9878 | 0.0304 | 0.0269 | 0.2491 | 0.2493 |
| ConvNeXt-Tiny | 1.1467 | 0.0497 | **0.0124** | 0.1998 | 0.1998 |
| Swin-Tiny | 1.0362 | 0.0186 | 0.0256 | 0.2230 | 0.2228 |
| E+C | 0.8918 | 0.0380 | 0.0233 | 0.1928 | 0.1922 |
| E+S | 0.9051 | 0.0447 | 0.0402 | 0.2130 | 0.2131 |
| C+S | 0.9513 | 0.0209 | 0.0206 | 0.1903 | 0.1902 |
| E+C+S (proposed) | 0.8613 | 0.0352 | 0.0210 | 0.1903 | 0.1898 |

Per-config 95% CIs for ECE and Brier (raw and scaled) are in the JSON under
`R2_temperature.<config>.raw_ci` / `scaled_ci`, if a column is wanted.

Replacement paragraph after the table:

> Before scaling, ConvNeXt-Tiny, the most accurate single backbone, has the highest ECE
> (0.0497). All three single backbones are overconfident on average, whereas every
> multi-backbone average is under-confident (from −0.0088 for C+S to −0.0263 for E+C+S).
> With one temperature parameter per model, ConvNeXt-Tiny's ECE falls to 0.0124 and the
> ensemble's to 0.0210. These reductions are point estimates: in paired bootstraps of raw
> minus scaled ECE with T held fixed, no configuration's reduction excludes zero
> (ConvNeXt-Tiny +0.0373, 95% CI [−0.0065, +0.0509], lower in 94.6% of resamples;
> ensemble +0.0142, [−0.0148, +0.0343], 82.3%), and scaling made ECE worse for Swin-Tiny
> (−0.0070, [−0.0200, +0.0105]). The scaled ensemble's ECE is also not significantly
> different from any other scaled configuration (e.g. vs ConvNeXt-Tiny +0.0086, 95% CI
> [−0.0217, +0.0271]). On Brier score, which combines calibration and
> discrimination, the scaled ensemble is significantly better than EfficientNet-B1
> (−0.0595, [−0.0830, −0.0359]), Swin-Tiny (−0.0329, [−0.0506, −0.0165]) and E+S
> (−0.0233, [−0.0360, −0.0111]), and not significantly different from ConvNeXt-Tiny,
> E+C or C+S. Scaling left Brier score essentially unchanged for every configuration (all
> raw-minus-scaled CIs include zero). On this test set, therefore, calibration does not
> separate the configurations and is not a reason to prefer the ensemble; what the
> ensemble adds is ranking quality.

Fitting the ensemble's temperature on the de-duplicated validation set instead of the
full 748 images changes T from 0.8360 to 0.8613 and test ECE from 0.0216 to 0.0210, so the
earlier fit was not materially affected by the 200 duplicate validation images. One
sentence saying so pre-empts the question.

## 7. Also check

- Contributions/highlights and the Conclusion: remove any wording that says the ensemble
  *improves* or *fixes* calibration, and any wording that temperature scaling
  *significantly* reduces ECE (R6: no reduction is significant).
- The old headline "ECE 0.0352 → 0.0216" may stay only as a point estimate, with the
  R6 CI next to it.
- Figure 6 (`fig:calibration`) has been regenerated (2026-11-14) with T=0.8613 fitted on the
  clean validation set. Upload `paper_ijist/figures/Figure_6.pdf` to Overleaf. The right panel
  is now ECE before/after per-model scaling with 95% bootstrap intervals. It no longer shows the
  over/under-confidence labels, so remove any caption text that refers to them. New caption:

  > Calibration on the de-duplicated 565-image test set. Left: reliability diagram of the
  > E+C+S ensemble before and after temperature scaling (T = 0.861, fitted on the 548-image
  > de-duplicated validation set). Right: 10-bin expected calibration error before and after
  > per-model temperature scaling, with 95% non-stratified percentile bootstrap intervals
  > (2,000 resamples). Binned ECE is biased upward under resampling, so an interval can lie
  > above its point estimate (ConvNeXt-Tiny after scaling).
