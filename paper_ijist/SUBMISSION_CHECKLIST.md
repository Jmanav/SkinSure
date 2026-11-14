# IJIST submission checklist for `main_revised.tex`

Checked 2026-11-14 against the repo-root file *IJIST Research Article Submission Requirements 2025–2026 … Checklist* (cited below as "checklist §N").

**Update (2026-11-14, after merging):** every patch in this pass has been applied. That includes the two compile-breaking fixes: the form-feed/tab corruption and the undefined `\botrule`. Rows 18, 19, 29, 30 and 40 were resolved afterwards and are marked DONE. Line numbers below are from before the merge, so they may be off by a few lines.

Line numbers refer to the current file. Status meanings:
- **PASS:** meets the requirement.
- **FIX:** I can fix it. A patch exists, or the action is noted.
- **AUTHOR:** needs input from an author.
- **OVERLEAF:** can only be checked by compiling.

## What the authors must supply

1. **ORCID iDs** for all five authors. IJIST requires ORCID, at minimum for the corresponding author.
2. **Email address for each co-author** (checklist §5). It can go in Research Exchange rather than the PDF.
3. **Corresponding author:** confirm Neha Katre, and give her full postal address (`:107`).
4. **Funding:** list agency and grant numbers, or write "This research received no specific grant…". It goes in three places: `\fundingInfo` (`:111`), the Financial Disclosure section, and Acknowledgments, because IJIST wants funding listed there.
5. **CRediT roles** for each author (`:826`).
6. **Acknowledgments text** (`:830`).
7. **AI-use disclosure:** confirm or edit the draft sentence. The patch adds it as a comment; the tool and version are needed.
8. **Ethics:** say whether an institutional IRB exemption letter exists or will be requested. The checklist recommends one. Also confirm the dataset licences (`:838`).
9. **Conflicts of interest:** confirm "none" (`:852`).
10. **Kaggle details** for the Melanoma Cancer Image Dataset and SDID: URL, uploader, version and access date. They're needed for the references and the Data Availability statement.
11. **ISIC decision:**
    - 195 of the 565 test images have ISIC filenames.
    - 43 of them, outside melanoma, are HAM10000 IDs, which conflicts with calling SDID "clinical".
    - Decide whether to cite HAM10000 and ISIC 2020, add the limitation sentence, and settle SDID's modality (`:271`).
12. **Code and data release:** the repository URL, and preferably a Zenodo DOI, for the Data Availability statement.
13. **Cover letter:** fill in the Editor-in-Chief check, the preprint status, all-author approval, and suggested reviewers (`cover_letter.tex`).

## Format and length

| # | Requirement (checklist §) | Status | Evidence | Action |
|---|---|---|---|---|
| 1 | Main text ≤5,000 words (§1) | PASS | 3,680 words now and 3,880 after patches, counting Introduction through Conclusion and excluding floats and equations; captions add 331 | None |
| 2 | Abstract ≤300 words, one paragraph, no citations (§2) | PASS | 284 words now and 286 after patches; one paragraph; no `\cite` | None |
| 3 | Abstract defines every abbreviation (§2, §8) | FIX | "95\% CI" is undefined (`:133`); ECE and AUC are defined | Patch 4 defines CI |
| 4 | ≤7 keywords (§3) | PASS | 7 (`:115`) | None |
| 5 | ≤3 key points (§2) | PASS | 3 (`:151–155`) | None |
| 6 | Title has no abbreviations, ≤20 words (§5) | PASS | 15 words; "Post-hoc" and "Melanin-Rich" are not abbreviations | None |
| 7 | Running title under 40 characters (§5) | PASS | "Ensemble Ranking for Melanin-Rich Skin" is 38 characters (`:66`) | None |
| 8 | Sections: Introduction / Materials and Methods / Results / Discussion / Conclusion, with Results and Discussion separate (§4) | PASS | `:160`, `:244`, `:476`, `:673`, `:793` | None |
| 9 | Figures plus tables ≤15 (§1, §7) | PASS | 5 tables + 4 figures = 9 | None |
| 10 | Every float cited, numbered in citation order (§7) | FIX | Tables are in order. Figures are not: calibration (`Figure_6.pdf`) is cited at `:564`, before the confusion matrix (`Figure_5.pdf`, `:619`), but placed after it | Patch 18 swaps the two figure environments |
| 11 | Abbreviations defined at first use in main text (§8) | FIX | Undefined: LLM `:253`, MLP and GELU `:347`, CI `:364` (first use precedes the definition at `:435`), LR (Table 2), fp32 `:423`, ROC `:490`, E/C/S shorthand `:517+` (defined only inside Table 3), Grad-CAM `:788`, pp (Table 4) | Patches 2, 5–10 and 15 |
| 12 | Every equation symbol defined (§8; Seghier's "give the exact equation") | FIX | Undefined: $p_{b,k}$ in eq. 1; Sens/Acc in eq. 2; $n$, acc and conf in eq. 3 | Patches 11–13 |
| 13 | Preprocessing and augmentation reported (§13; Seghier's rules on "ambiguous preprocessing procedures") | FIX | Never described. `:391` says "Full augmentation … details … are given in Table~\ref{tab:hyperparams}", but that table has no augmentation | Patch 14 adds a paragraph. Values were checked against `src/models/*_5class.ipynb` (RandomCrop 224 from 256, flips, rotation 30, ColorJitter 0.4/0.4/0.3/0.1, RandomAffine translate 0.1/shear 10/scale 0.85–1.15, grayscale 0.05, RandomErasing 0.25 at 0.02–0.2, gradient clip 1.0) and the old draft `paper/main_updated.tex:381–388, 846–860` |
| 14 | Units SI, spelling consistent (§8) | PASS | American spelling throughout; the only British forms are "colour" in a comment and "modelling" in a reference title | None |
| 15 | Tables editable, with titles and captions, no vertical rules (§7) | PASS | `tabular` with booktabs; every table has a caption | None |
| 16 | Tables compile | FIX + OVERLEAF | `\botrule` (Springer macro) is used in all 5 tables but is defined by neither `USG.cls` nor booktabs. Lines 543 and 599 contain a literal form-feed and tab instead of `\footnotesize\setlength{\tabcolsep}`: the form-feed would print "ootnotesize" and `\setlength` would fail | Patches 1–3. Then compile and check that the two `table*` floats fit the text width |
| 17 | Legends listed in text; figures have legends (§4, §7) | PASS | All 9 floats have captions in the Free Format PDF | Revisit at revision if Wiley asks for a separate legend list |
| 18 | Figure files: separate, high-resolution, vector for line art, legible at 1800 px (§7) | DONE (fonts) | Regenerated with `pdf.fonttype=42`; all four PDFs now embed TrueType (CIDFontType2) fonts and no Type 3. The ROC PNG is still 1,272 px wide, so upload the PDFs. Original evidence: | All four PDFs are vector. They contain **Type 3 fonts** (matplotlib default), which some Wiley production systems reject. PNGs are 300 dpi, but `Figure_4.png` is only 1,272 px wide (below the 1,800 px peer-review guide); the PDFs avoid this | Set `matplotlib.rcParams['pdf.fonttype'] = 42` in `scripts/generate_ijist_figures.py` and regenerate (not done; outside this pass). Upload the PDFs |
| 19 | Figure file naming "Figure_1…" (§7) | DONE | Files renamed to match the printed numbers: `Figure_1` comparison, `Figure_2` ROC, `Figure_3` calibration, `Figure_4` confusion; `\includegraphics` updated. Original evidence: | Files are `Figure_3..6.pdf` but print as Figures 1–4. After patch 18 the mapping is 1 = `Figure_3`, 2 = `Figure_4`, 3 = `Figure_6`, 4 = `Figure_5` | At upload, rename to `Figure_1..4.pdf` and update the `\includegraphics` names, or upload under the printed numbers |
| 20 | Patient images: licence to reproduce (§7, §10) | PASS | No patient images appear in any figure | None |
| 21 | Compiles cleanly; widths and float placement | OVERLEAF | Not compiled here (no TeX engine) | Compile `main_revised.tex` with `template/USG.cls` and the 4 figure PDFs |

## Title page and authorship

| # | Requirement | Status | Evidence | Action |
|---|---|---|---|---|
| 22 | Full names and affiliations (§5) | PASS | `:92–105` | None |
| 23 | Co-author emails (§5) | AUTHOR | Only the corresponding author's email is given | Item 2 above |
| 24 | ORCID (§5) | AUTHOR | None present | Item 1 above |
| 25 | Corresponding author with postal address (§5) | AUTHOR | Email only (`:107–109`) | Item 3 above |

## References

| # | Requirement | Status | Evidence | Action |
|---|---|---|---|---|
| 26 | Consistent numbered style (§6) | PASS | Inline `thebibliography` in Vancouver first-citation order (reordered 2026-11-14); every `\cite` resolves | None |
| 27 | DOIs wherever available (§6) | FIX | Only refGBD, refErythema, refPAD and ref10 carry DOIs. ref2–ref6, ref11–ref17, ref26, ref27 and refF17k have none | Add DOIs in the bibliography pass (citation fork's area; not patched here) |
| 28 | Datasets cited in the reference list (§6, Wiley "Expects Data") | AUTHOR + FIX | F17k, PAD-UFES-20 and DermaCon-IN are cited. The Melanoma Cancer Image Dataset and SDID are not; HAM10000 and ISIC 2020 depend on the ISIC decision | Item 10 above |
| 29 | Peer-reviewed version preferred over arXiv (§6) | DONE | The citation check moved refCalFair to MELBA (2025) and refLoRAEns to TMLR (2026). Original evidence: | refCalFair and refLoRAEns are arXiv-only | Citation fork: check for published versions |
| 30 | **Foundational methods cited** (§6, §13; a reviewer will expect them) | DONE | Added and cited at first mention: refEffNet, refSwin, refConvNeXt, refNaeini, refGuo, refBrier, refKumar. Bibliography reordered into citation order (28 entries). Original evidence: | Not cited anywhere: the backbones' original papers (EfficientNet, Swin, ConvNeXt; the text cites `ref27`/SE-Net, `ref11` and `ref12` instead), temperature scaling and ECE, Brier score, and the claim that binned ECE is biased upward (`:471`) | Add to the bibliography and cite at first mention. Candidates below are from memory; verify each before adding: Tan & Le, *EfficientNet*, ICML 2019 (PMLR 97:6105–6114); Liu et al., *Swin Transformer*, ICCV 2021, pp. 10012–10022; Liu et al., *A ConvNet for the 2020s*, CVPR 2022, pp. 11976–11986; Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017 (PMLR 70:1321–1330); Naeini et al., *Obtaining Well Calibrated Probabilities Using Bayesian Binning*, AAAI 2015; Brier, *Mon. Weather Rev.* 78(1):1–3, 1950; Kumar et al., *Verified Uncertainty Calibration*, NeurIPS 2019 (ECE estimator bias) |

## Mandatory statements (§10)

| # | Statement | Status | Evidence | Action |
|---|---|---|---|---|
| 31 | Data Availability Statement in Wiley template wording, with resources and URLs | FIX + AUTHOR | Lists names only, with a printed placeholder (`:860–863`) | Patch 19 adds references, the PAD-UFES-20 DOI and the released artifacts. Kaggle URLs and the repository DOI are AUTHOR |
| 32 | Ethics/IRB statement | AUTHOR | Present (`:838–845`); licence and IRB-exemption check pending | Item 8 above |
| 33 | Patient consent statement | PASS | `:847–850` | None |
| 34 | Conflicts of interest | AUTHOR | "No conflicts" printed, but not yet confirmed (`:852–855`) | Item 9 above |
| 35 | Funding, in Acknowledgments and as a Funding line | AUTHOR | `\fundingInfo` prints "VERIFY: …"; Financial Disclosure is empty | Item 4 above |
| 36 | Author Contributions (CRediT) | AUTHOR | Empty (`:826`) | Item 5 above |
| 37 | Acknowledgments | AUTHOR | Empty (`:830`) | Item 6 above |
| 38 | AI-use disclosure (Wiley: Methods or Acknowledgments, in detail) | AUTHOR | Empty heading (`:865`) | Patch 20 adds a draft as a comment; item 7 above |
| 39 | Supporting Information legends listed (§4 item 19) | FIX | `:350` cites "Supporting Information S1", but there is no SI legend list | Patch 20 adds a Supporting Information section with the S1 legend |
| 40 | Supporting Information S1 file exists (§11) | DONE (OVERLEAF) | `paper_ijist/supporting_information/S1_architectural_details.tex`: standalone, checked against the training notebooks; not compiled yet | Compile it to PDF for upload |
| 41 | Preprint disclosure (§10, §11) | AUTHOR | No preprint yet | State it in the cover letter if one is posted before submission |

## Reporting and rigor (§13, Editor-endorsed)

| # | Item | Status | Evidence | Action |
|---|---|---|---|---|
| 42 | De-duplication and leakage reported (§13.1) | PASS | pHash audit, 162/727 test and 200/748 validation images removed (`:318–328`) | None |
| 43 | Patient-level splits where IDs exist (PAD-UFES-20 has patient IDs) (§13.1) | PASS (as limitation) | Stated as a limitation (`:314`, `:752`) | Optional: check PAD-UFES-20 patient overlap across splits |
| 44 | CIs and paired tests (§13.3) | PASS | Paired bootstrap for every comparison (Tables 4–5) | None |
| 45 | ECE, MCE and Brier with reliability diagram, before and after temperature scaling (§13.3) | PASS | Table 5, Figure 4 (after patch 18) | None |
| 46 | Ablation, equal vs tuned weights (§13.4) | PASS | Table 3; validation weight search at `:358–365` | None |
| 47 | Per-skin-tone subgroup metrics (§13.6) | PASS (as limitation) | No consistent labels; preliminary ITA result stated as a limitation | None |
| 48 | SOTA comparison on identical splits (§13.5) | PASS (as limitation) | No prior-work numbers are compared; the Discussion compares approach only | None |
| 49 | Seeds and multiple runs (§13.2) | PASS (as limitation) | Single seed stated as the Second limitation | Optional: 3 seeds per backbone if a reviewer asks |
| 50 | Hardware, training time (§13.7) | PASS | `:422–430` | Inference latency is not reported (optional) |
| 51 | CLAIM 2024 checklist as SI (§11, §13.7) | FIX | Not prepared | Recommended: draft a CLAIM checklist as Supporting Information S2 |
| 52 | Public code with DOI (§13.7) | AUTHOR | No repository URL yet | Item 12 above |

## Files to upload (§9)

- **"Main Document – LaTeX PDF":** the compiled `main_revised.tex`.
- **"LaTeX Supplementary File":** `main_revised.tex`, `USG.cls` and the other template `.sty` files it loads, and the 4 figure PDFs.
- **Supporting Information:** `supporting_information/S1_architectural_details.tex` (compile to PDF) and an optional CLAIM checklist.
- **Cover letter, compiled to PDF:** `cover_letter.tex` (VERIFY fields to fill in).
