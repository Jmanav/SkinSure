# Candidate citations for the 7 citation VERIFYs in `paper_ijist/main.tex`

Found 2026-11-14 by web search. The bibliographic details (authors, venue, volume, DOI) were confirmed
against publisher, arXiv, PubMed or Mendeley pages. **No full text was read**, so an author
still has to confirm that each source supports the sentence it is attached to. Entries use the
draft's existing `\bibitem` style.

---

## 1. `main.tex:153` — "Dermatological disorders are a major health burden worldwide …"

**Candidate:** Global Burden of Disease estimate for skin disease. It supports "major health burden
worldwide": skin disease was the 4th leading cause of non-fatal disability in 2013.

```latex
\bibitem{refGBD}
Karimkhani, C., Dellavalle, R.P., Coffeng, L.E., Flohr, C., Hay, R.J., Langan, S.M., et al.:
Global skin disease morbidity and mortality: An update from the Global Burden of Disease
Study 2013. JAMA Dermatology \textbf{153}(5), 406--412 (2017).
https://doi.org/10.1001/jamadermatol.2016.5538
```

It does **not** support the second half, "early, accurate diagnosis is central to effective
treatment". Either cite it after "worldwide" only and leave the second clause as a general
premise, or drop the clause.

## 2. `main.tex:168` — erythema masked / appears as hyperpigmentation in melanin-rich skin

**Candidate (primary study):** in black children, reliance on erythema scores underestimated
atopic dermatitis severity, so erythema is a misleading sign in darker skin.

```latex
\bibitem{refErythema}
Ben-Gashir, M.A., Seed, P.T., Hay, R.J.: Reliance on erythema scores may mask severe atopic dermatitis in
black children compared with their white counterparts. British Journal of Dermatology
\textbf{147}(5), 920--925 (2002). https://doi.org/10.1046/j.1365-2133.2002.04965.x
```

Seed's initials (P.T.) are from memory; check them on the journal page
(academic.oup.com/bjd/article/147/5/920/6635063).

The search found no single peer-reviewed review covering "masked **or** appears as
hyperpigmentation" in general. If a broader source is wanted, the usual one is the textbook
*Taylor and Kelly's Dermatology for Skin of Color* (McGraw-Hill). Get the edition and chapter
from a library copy; it was not verified here. Alternatively, narrow the sentence to eczema,
which this study supports.

## 3. `main.tex:202` and `:637` — "to our knowledge … not examined" novelty claims

These are not citation gaps; each is a claim to check. Closest prior work found:

```latex
\bibitem{refCalFair}
Dominique, B., Lam, P., Kurtansky, N., Weber, J., Kose, K., Rotemberg, V., Dy, J.: On the role
of calibration in benchmarking algorithmic fairness for skin cancer detection. arXiv preprint
arXiv:2511.07700 (2025)
```

It measures ECE and reliability across subgroups, including skin tone, for the top ISIC 2020
models and reports calibration imbalance with over-diagnosis in darker skin. It is
single-model, melanoma/dermoscopy, and not a melanin-rich corpus, so the claim "calibration of
heterogeneous CNN-transformer soft-voting ensembles on a melanin-rich clinical corpus" still
appears new. **Cite it in the Introduction next to the novelty sentence.** A reviewer who knows
it and doesn't see it cited will question the claim.

Not done: reading ref12–ref17's results sections. The Discussion text already says they report
accuracy/AUC only; an author should skim each one for "calibration" or "ECE" before
submission.

## 4. `main.tex:634` — LoRA-Ensemble (deep ensembles + calibration on HAM10000)

The paper exists and the claim is supported: it evaluates accuracy and ECE on HAM10000 and
compares against an explicit deep ensemble.

```latex
\bibitem{refLoRAEns}
M\"{u}hlematter, D.J., Halbheer, M., Becker, A., Narnhofer, D., Aasen, H., Schindler, K.,
Turkoglu, M.O.: LoRA-Ensemble: Efficient uncertainty modelling for self-attention networks.
arXiv preprint arXiv:2405.14438 (2024)
```

The author list is from memory; the search confirmed only title, arXiv ID and ETH Zurich origin.
Check it on arxiv.org/abs/2405.14438, and check whether a peer-reviewed version exists
(cite that instead if so). Insert `\cite{refLoRAEns}` after "HAM10000 corpus," at `:633`.

## 5. `main.tex:246` / `:862` — dataset citations

**Fitzpatrick17k** (confirmed: CVF open access, arXiv 2104.09957, pp. 1820–1828):
```latex
\bibitem{refF17k}
Groh, M., Harris, C., Soenksen, L., Lau, F., Han, R., Kim, A., Koochek, A., Badri, O.:
Evaluating deep neural networks trained on clinical images in dermatology with the
Fitzpatrick 17k dataset. In: Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition (CVPR) Workshops, pp. 1820--1828 (2021)
```
(The author list after Soenksen is from memory; check it against the CVF page.)

**PAD-UFES-20** (confirmed: article DOI and Mendeley DOI, version 1, 7 July 2020):
```latex
\bibitem{refPAD}
Pacheco, A.G.C., Lima, G.R., Salom\~{a}o, A.S., et al.: PAD-UFES-20: A skin lesion dataset
composed of patient data and clinical images collected from smartphones. Data in Brief
\textbf{32}, 106221 (2020). https://doi.org/10.1016/j.dib.2020.106221. Data: Mendeley Data,
V1, https://doi.org/10.17632/zr7vgbcyr2.1
```

**Melanoma Cancer Image Dataset** and **SDID**: **not identified.** No Kaggle listing with
these exact names could be confirmed from search; third-party mirrors describe a Kaggle
"Melanoma Cancer Image Dataset" of 13,900 images at 224×224, but without an uploader or URL.
Whoever downloaded them must supply the Kaggle URL, uploader and version. Format:
`Uploader: Title [Data set]. Kaggle (Year). URL (accessed DD Month YYYY)`.

### Check before citing: ISIC-archive images in the corpus

195 of the 565 clean test images have `ISIC_xxxxxxx` filenames (BCC 98, melanoma 52,
keratosis 45; none in eczema or tinea). IDs in the `ISIC_0024306–0034320` range are
HAM10000 images; 7-digit IDs such as `ISIC_6777986` match the ISIC 2020 challenge set.
ISIC/HAM10000 is not among the five named sources, so these images most likely reached
the corpus through the Kaggle melanoma/SDID repackagings. If so, the original datasets
should also be cited (their licences require attribution):

```latex
\bibitem{refHAM}
Tschandl, P., Rosendahl, C., Kittler, H.: The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data
\textbf{5}, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

\bibitem{refISIC2020}
Rotemberg, V., Kurtansky, N., Betz-Stablein, B., Caffery, L., Chousakos, E., Codella, N.,
et al.: A patient-centric dataset of images and metadata for identifying melanomas using
clinical context. Scientific Data \textbf{8}, 34 (2021).
https://doi.org/10.1038/s41597-021-00815-z
```

This also bears on the framing: ISIC/HAM10000 dermoscopy is predominantly lighter-skinned, and
the Discussion (`:630`) criticises prior work for exactly that. The existing limitation about
missing skin-tone labels should say that a share of the malignant-class images are dermoscopic
ISIC-archive images. This is a filename observation, not a per-source analysis; do not report
per-source accuracy from it.

## 6. `main.tex:783` — `ref1` (Aboulmira et al., uncited)

Two options:
- **Drop it** (simplest; it is cited nowhere).
- **Repurpose it** where the text says ML/DL skin-disease classification is an active field,
  e.g. the first sentence of the ensemble paragraph (`:190`), which it does support as a
  methods survey.

Recommendation: drop it unless a methods-survey citation is wanted.
