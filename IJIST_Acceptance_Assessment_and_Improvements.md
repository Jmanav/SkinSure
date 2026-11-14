# IJIST Manuscript: Acceptance Assessment and Priority Improvements

## 1. How likely is acceptance with the current methods?

I do not have IJIST acceptance statistics. The percentages below are my
estimates, not journal data.

**Current estimate: 30--40% chance of eventual acceptance**, most likely
after a major revision. Desk rejection is not the main risk. The topic
fits the journal's scope, and the manuscript is honest and reasonably
well reported.

A reviewer would likely raise these concerns:

-   **Limited novelty:** The paper averages three off-the-shelf
    backbones. The calibration finding is the main contribution, but the
    reported ECE improvement is modest (0.0352 to 0.0216) and has no
    confidence interval.
-   **Single-run evaluation:** The study uses one split, one seed, and
    565 test images. The ensemble's AUC advantage over its subsets is
    only 0.0015--0.0047; seed variation could exceed that gap.
-   **Test-set configuration concern:** The validation-selected weights
    also achieved higher accuracy (88.85% versus 87.79%). The selection
    procedure and separation of validation from test decisions need to
    be made unambiguous.
-   **No external validation:** The corpus combines five sources with
    different modalities. The model may learn source-specific patterns
    rather than disease features.
-   **Unsupported "melanin-rich" framing:** Consistent skin-tone labels
    are unavailable, so the manuscript cannot establish that the dataset
    or evaluation specifically represents melanin-rich skin.

## 2. Are the suggested experiments relevant?

Several high-value fixes require no retraining because the logits are
cached. The proposed experiments differ substantially in value.

### Cheap experiments --- no GPU, highest value per hour

  -----------------------------------------------------------------------
  Experiment                          Why a reviewer cares
  ----------------------------------- -----------------------------------
  Refit temperature on the clean      The current temperature was fitted
  548-image validation set            using a validation set with 26%
                                      contamination. This makes the
                                      calibration headline vulnerable.

  Temperature-scale ConvNeXt alone    A reviewer may ask whether
  and compare it with the ensemble    calibrated ConvNeXt (88.67%)
                                      performs similarly. If it does, the
                                      claim that the ensemble improves
                                      calibration becomes weaker.

  Add confidence intervals for ECE    An ECE difference of 0.0136 on 565
  and its reduction, plus Brier score images needs uncertainty estimates
                                      and a complementary calibration
                                      metric.

  Run paired bootstraps for ensemble  This tests the comparisons and
  vs. E+C, E+S, E, and C; equal       configuration choices reported in
  vs. 0.3/0.5/0.2 weights; and the    the results.
  validation-selected configuration   

  Report test accuracy by source, if  This directly examines
  source tags exist                   source-related performance
                                      differences without retraining.
  -----------------------------------------------------------------------

### Retraining experiments --- GPU required

-   **Leave-one-source-out (LOSO):** The most important of the three
    retraining options. It directly tests whether calibration and
    performance survive source-level distribution shift, which aligns
    with the paper's central theme. However, some classes may occur in
    only one source, making certain folds undefined. Performance may
    also drop sharply. A drop is still informative if reported honestly.
-   **Three to five seeds per backbone:** Worth doing. This is the
    clearest way to assess whether a 0.0047 AUC difference is larger
    than ordinary run-to-run variation. The estimated cost is 9--15
    training runs.
-   **A plain ResNet-50 or ViT baseline:** Lowest priority. It does not
    directly strengthen the calibration claim, and the Limitations
    section already acknowledges the lack of an external
    state-of-the-art comparison. Skip it for now.

## 3. Current position versus expected position after improvements

  ---------------------------------------------------------------------------
  Area              Current           After cheap fixes     After cheap
                                                            fixes + LOSO +
                                                            seeds
  ----------------- ----------------- --------------------- -----------------
  Calibration claim Temperature       More defensible, with Also tested under
                    fitted on         CIs and               source shift
                    contaminated      calibrated-ConvNeXt   
                    validation set;   comparison            
                    no CI                                   

  Ensemble          Two of five       All listed            Also checked
  superiority       comparisons       comparisons tested;   against seed
                    tested            configuration         variation
                                      selected on           
                                      validation            

  Source            Unaddressed       Per-source breakdown  Directly tested
  confounding                                               through LOSO

  Likely reviewer   Major revision,   Major revision,       Minor or major
  response          with meaningful   likely survivable     revision
                    rejection risk                          

  Rough acceptance  30--40%           45--55%               55--65%
  estimate                                                  
  ---------------------------------------------------------------------------

*These are subjective estimates, not measured probabilities or journal
statistics.*

## 4. Recommendation

Do the cheap block first. It is likely to take days rather than
requiring substantial GPU time, and it addresses the most immediate
weaknesses.

After that, prioritize:

1.  **Leave-one-source-out**, if GPU time and class/source coverage
    permit.
2.  **Three to five seeds per backbone**, to quantify run-to-run
    variation.

Do not spend time on the plain ResNet-50 or ViT baseline unless a
reviewer or later result gives a specific reason to add it.

The goal is not to make the paper perfect. It is to make its central
claim withstand the obvious reviewer objections.

### Be prepared to change the paper's central framing

The cheap experiments may change the story. If temperature-scaled
ConvNeXt matches the ensemble, the paper should move away from:

> The ensemble fixes calibration.

A more defensible framing would be:

> Calibration, rather than accuracy alone, should guide model selection.

The results should determine the framing---not the other way around.

## 5. Existing draft corrections and developer responsibilities

The three errors identified in the earlier draft have already been fixed
in `main.tex`:

-   The abstract AUC claim.
-   The statement that no weight search was performed.
-   The statement that the reported configuration was the only
    configuration.

The developers still need to run the experiments because the code cannot
be executed from this review. Once the results are available, the
corresponding paper text can be updated.

**Immediate next action:** Add the cheap experiments to
`improvements.MD`, Section E. Run them, record the outputs, and revise
the manuscript based on the results.
