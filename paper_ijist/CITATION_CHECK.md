# Citation check — `paper_ijist/main_revised.tex` (2026-11-14)

The six new references and refs 12–17 were checked against primary pages (arXiv abstract/HTML, PMC,
publisher/repository records) or, where marked, search-indexed abstracts. Corrections are in
`scratchpad/patch_citations.json` (9 patches, each validated to match `main_revised.tex` exactly once).
`main_revised.tex` itself was not edited.

Status key: **confirmed** = matches the source; **corrected** = the draft was wrong and a patch fixes
it; **not confirmed** = the source could not be read at the needed level.

## 1. New references

### refGBD — Karimkhani et al. 2017
| Field | Status | Note |
|---|---|---|
| Authors (first six + et al.) | confirmed | Karimkhani C, Dellavalle RP, Coffeng LE, Flohr C, Hay RJ, Langan SM… (LSHTM / Erasmus repository records) |
| Title, venue, vol/pages, year, DOI | confirmed | JAMA Dermatol 153(5):406–412 (2017), doi:10.1001/jamadermatol.2016.5538 |
| PMID | not confirmed | 28249066 per a repository record; not checked on PubMed itself |
| **Claim support** | **corrected** | The draft said "fourth leading cause of non-fatal disease burden". The abstract says "Excluding mortality, skin diseases were the fourth leading cause of disability worldwide" (GBD 2013). Patch 1 uses the abstract's wording and year. The clause "early, accurate diagnosis is central to effective treatment" stays uncited. |

Sources: https://repub.eur.nl/pub/99823 · https://researchonline.lshtm.ac.uk/id/eprint/3582132

### refErythema — Ben-Gashir, Seed & Hay 2002
| Field | Status | Note |
|---|---|---|
| Authors / initials | confirmed | M.A. Ben-Gashir, P.T. Seed, R.J. Hay (the "from memory" VERIFY is removed by patch 6) |
| Title, venue, vol/pages, year, DOI | confirmed | Br J Dermatol 147(5):920–925 (2002), doi:10.1046/j.1365-2133.2002.04965.x |
| **Claim support** | **corrected (wording)** | The draft said reliance on erythema "underestimates disease severity". The paper's conclusion is that "erythema can be a misleading indicator of severity in black children", and its title is "…may mask severe atopic dermatitis…". Patch 2: "reliance on erythema scores can mask severe disease in black children". It still covers eczema only, so the VERIFY about a broader source stays. |

Source: https://academic.oup.com/bjd/article/147/5/920/6635063 (via search index)

### refCalFair — Dominique et al. 2025
| Field | Status | Note |
|---|---|---|
| Authors | confirmed | Dominique B, Lam P, Kurtansky N, Weber J, Kose K, Rotemberg V, Dy J |
| Venue | **corrected** | Now published: *Machine Learning for Biomedical Imaging* 3 (2025), doi:10.59275/j.melba.2025-ae66 (arXiv journal-ref). Patch 8 updates the entry. |
| Title | not confirmed | The arXiv abstract page title is "…in Benchmarking Algorithmic Fairness…"; the arXiv HTML header reads "…in Algorithmic Fairness Benchmarking…". Use the MELBA page's title (VERIFY left in the entry). |
| **Claim support (Intro)** | **corrected — not supported as written** | The draft said "single dermoscopic models showed calibration imbalance across subgroups including skin tone". Full text: the audited models are **ensembles** ("an ensemble of eighteen CNN models … 90 sets of model weights"; "an ensemble of fifteen EfficientNet models"), and "Somewhat surprisingly, we do not see FST as a strong factor of (mis)calibration." The abstract supports over-diagnosis and calibration issues on new datasets, across subgroups defined by sex, Fitzpatrick skin tone and age. Patch 3 rewords to exactly that and states that skin tone was not a strong factor. |
| **Claim support (Comparison section)** | **corrected** | "benchmarked across skin-tone subgroups for single dermoscopic models" becomes "audited across sex, skin-tone, and age subgroups for the leading ISIC 2020 dermoscopic ensembles" (patch 5). |

Sources: https://arxiv.org/abs/2511.07700 · https://arxiv.org/html/2511.07700v1

> Note: `CITATION_CANDIDATES.md` §3 described this paper as reporting "calibration imbalance with
> over-diagnosis in darker skin". That description is wrong and should not be reused.

### refF17k — Groh et al. 2021
| Field | Status | Note |
|---|---|---|
| Authors | confirmed | Groh M, Harris C, Soenksen L, Lau F, Han R, Kim A, Koochek A, Badri O (arXiv abstract page); patch 7 removes the VERIFY |
| Venue, pages, year | confirmed | CVPR 2021 Workshops (CVF open access, ISIC workshop), pp. 1820–1828; arXiv journal-ref matches |
| Claim support | confirmed | Dataset citation; the abstract also supports "darker skin is underrepresented" |

Source: https://arxiv.org/abs/2104.09957

### refPAD — Pacheco et al. 2020
| Field | Status | Note |
|---|---|---|
| Authors | confirmed | Pacheco AGC, Lima GR, Salomão AS, … (19 authors; "et al." is fine) |
| Venue, vol, article no., year, DOI | confirmed | Data in Brief 32:106221 (2020), doi:10.1016/j.dib.2020.106221; PMID 32939378 |
| Data DOI | confirmed | Mendeley Data V1, doi:10.17632/zr7vgbcyr2.1 (checked in the earlier search pass) |
| Claim support | confirmed | Dataset citation; the paper describes smartphone clinical images |

Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321

### refLoRAEns — Mühlematter et al.
| Field | Status | Note |
|---|---|---|
| Authors | confirmed | Mühlematter DJ, Halbheer M, Becker A, Narnhofer D, Aasen H, Schindler K, Turkoglu MO |
| Venue | **corrected** | arXiv journal-ref: *Transactions on Machine Learning Research*, 2026 (v5, 7 Mar 2026). Patch 9 cites TMLR and removes the VERIFY. |
| **Claim support** | confirmed | §3.5 "HAM10000 Lesion Classification": Table 2 reports accuracy, F1, ECE, NLL and Brier for a single network, MC Dropout, Snapshot, BatchEnsemble, **Explicit Ensemble** (16 members) and LoRA-Ensemble on HAM10000. This supports "deep ensembles evaluated on the dermoscopic HAM10000 corpus" with calibration. |

Sources: https://arxiv.org/abs/2405.14438 · https://arxiv.org/html/2405.14438v5

## 2. refs 12–17: calibration and dataset claims

Checked at abstract level (search-indexed abstracts and repository records); **no full texts were read**.

| Ref | Model type | Datasets (per abstract) | Calibration/ECE/uncertainty in abstract? |
|---|---|---|---|
| ref12 ConvNeXt-ST-AFF (IEEE Access 11, 2023; doi:10.1109/ACCESS.2023.3324042) | Feature fusion of ConvNeXt + Swin (conv + attention) | "two datasets", **names not confirmed** | none found |
| ref13 FUSCANet (IEEE Access 2025; doi:10.1109/ACCESS.2025.3577740) | **Single** MobileViT-based model, not an ensemble | PAD-UFES-20, HAM10000, ISIC 2019, private | none found |
| ref14 SkinEHDLF (Sci Rep 15, 2025) | Hybrid ConvNeXt + EfficientNetV2 + Swin (secondary summary) | ISIC 2024 (3D-TBP crops), per secondary summary | none found (accuracy/precision/AUROC reported) |
| ref15 Thwin & Park (Appl Sci 14:5599, 2024; doi:10.3390/app14135599) | CNN-only ensemble (VGG16, Inception-V3, ResNet-50), weighted averaging | ISIC 2018, HAM10000 | none found (accuracy) |
| ref16 Thwin & Park (Eng 5(4):2805–2820, 2024; doi:10.3390/eng5040146) | CNN-only ensembles (segmentation and classification) | ISIC | none found (Dice/IoU/accuracy) |
| ref17 CFI-Net (IEEE JBHI 28(9), 2024; doi:10.1109/JBHI.2024.3411658) | CNN ensemble with Choquet fuzzy integral | Two Mpox sets, a foot ulcer set, a mouth/oral disease set | none found (accuracy); uses Grad-CAM |

**Verdicts on the manuscript's claims:**
- **Intro novelty sentence** ("calibration of heterogeneous convolutional-transformer soft-voting
  ensembles has not been examined on a melanin-rich clinical corpus"): **holds at abstract level.**
  None of refs 12–17 reports calibration. refCalFair examines calibration of CNN ensembles on
  dermoscopic data, not this setting. ref14 is architecturally the closest (ConvNeXt + EfficientNetV2 +
  Swin); its full text should be checked for any calibration result before submission.
- **Comparison section, as drafted** ("Heterogeneous ensembles combining convolutional and
  attention-based backbones … on dermoscopic benchmarks … justified on accuracy and AUC alone … datasets
  drawn predominantly from lighter Fitzpatrick skin types"): **overstated.**
  - ref15–ref17 are CNN-only ensembles.
  - ref13 is a single model.
  - ref17's datasets are Mpox, foot-ulcer and oral images, not dermoscopic benchmarks.
  - Not every paper is AUC-centred.

  Patch 5 rewrites the sentence to "ensembles and fusion models built from convolutional and, in
  several cases, attention-based backbones … accuracy-type metrics … most are conducted on dermoscopic
  archives such as ISIC and HAM10000". "Most" is four of six (refs 13–16); ref12's datasets are
  unconfirmed.
- **Discussion** ("the ensemble literature we build on reports accuracy and AUC"): **softened** to
  "accuracy-type metrics" (patch 4).

Sources: https://pure.ul.ie/en/publications/convnext-st-aff-a-novel-skin-disease-classification-model-based-o/ ·
https://pure.ul.ie/en/publications/fuscanet-enhancing-skin-disease-classification-through-feature-fu/ ·
https://library.kab.ac.ug/Record/doaj-art-43099755640d4019a623e2996f65b147 ·
https://www.mdpi.com/2076-3417/14/13/5599 · https://www.mdpi.com/2673-4117/5/4/146 ·
https://pesquisa.bvsalud.org/portal/resource/esSiqueira/mdl-38857139

## 3. Outside this check's scope, but found

- **Backbone citations in Model Architecture** (`main_revised.tex`, Model Architecture paragraph):
  - ConvNeXt-Tiny is cited to **ref12**, a ConvNeXt+Swin *fusion application* paper, not the
    original ConvNeXt (Liu et al., CVPR 2022).
  - Swin-Tiny is cited to **ref11** (Ayas 2023, a Swin application), not the original Swin
    Transformer (Liu et al., ICCV 2021).
  - EfficientNet-B1 is cited to **ref27** (SE-Net), not EfficientNet (Tan & Le, ICML 2019).

  A reviewer will expect the original architecture papers. Adding them means three new
  bibliography entries and a bibliography re-order, which this check did not do.
- **ref14 article number** (14913) and **ref12 dataset names** were not confirmed.

## 4. Unresolved items

1. refCalFair's exact published title on the MELBA page.
2. ref12's datasets, and a full-text check of ref14 for any calibration result.
3. The original-architecture citations (§3).
4. A broader source for erythema appearing as hyperpigmentation (the existing VERIFY).
