# Evaluation of Sclera Segmentation Models

**ERUA · Issue #38 · 4 December 2026**

## 1. Evaluation in the literature

The task is to delineate visible sclera in RGB eye photographs, including visible pigmentation. Published benchmarks evaluate submitted masks against manual reference masks. SSBC 2020 examined mobile devices and acquisition conditions. SSRBC 2023 also studied recognition, with separate metrics for segmentation and recognition. SSBC 2026 evaluated foundation-model adaptation and label-efficient training in separate tracks. For ERUA, the primary outcomes are anatomical mask quality and preservation of the tissue used for subsequent pigmentation analysis [1–3].

Representative methods include FCN and GAN segmenters [4], the residual encoder–decoder Sclera-Net [5], the attention-assisted U-Net ScleraSegNet [6], and the Swin Transformer–CNN Sclera-TransFuse [7, 8]. Multiclass approaches such as OcularSeg help motivate separate assessment of neighbouring ocular structures [9].

## 2. Metrics and a worked example

Let TP be correctly included sclera pixels, FP incorrectly included background pixels, FN missed sclera pixels and TN correctly excluded background pixels. The example uses one 100-pixel mask with **TP = 12, FP = 4, FN = 8 and TN = 76**. SSRBC 2023 gives the positive-class formulas in **§3.4**. Metric selection and limitations follow the general validation guidance in [2, 10, 11].

| Metric | Formula and example | Interpretation |
|---|---|---|
| Accuracy | (TP + TN) / (TP + FP + FN + TN) = 88/100 = **88%** | Overall pixel agreement. A large background can dominate. |
| Precision | TP / (TP + FP) = 12/16 = **75%** | Purity of the predicted sclera. High values can accompany missed tissue. |
| Recall | TP / (TP + FN) = 12/20 = **60%** | Coverage of reference sclera. High values can accompany leakage. |
| F1 / Dice | 2TP / (2TP + FP + FN) = 24/36 ≈ **66.7%** | Positive-class overlap and the harmonic mean of Precision and Recall when defined. It does not locate errors. |
| IoU | TP / (TP + FP + FN) = 12/24 = **50%** | Shared fraction of the foreground union. For the same binary counts, Dice = 2IoU / (1 + IoU) where defined. Separately averaged scores need not obey that identity. |

The example’s 88% Accuracy coexists with eight of twenty reference sclera pixels being missed. **Boundary F1** complements overlap. ERUA computes boundary Precision as the fraction of predicted contour pixels within a distance tolerance of the reference contour, and boundary Recall by reversing the direction. Their harmonic mean is Boundary F1. The scorer extracts inner contours with a 3 × 3 erosion and uses Euclidean distance with a default tolerance of three source-image pixels. Boundary F1 requires spatial information beyond the four pixel counts and depends on contour extraction, resolution and tolerance. Record the convention before testing [12, E2].

## 3. Comparing predictions with reference masks

Define the visible-sclera class and exclusion rules before annotation. Use independently reviewed reference masks and adjudicate ambiguous borders. Keep both eyes and repeat captures from a participant in the same split. Freeze the crop, threshold and cleanup settings on validation data. Map predictions back to the EXIF-oriented source grid, use nearest-neighbour interpolation for discrete labels if resampling is needed, and confirm matching IDs, dimensions, class polarity and spatial alignment. Score raw and cleaned masks separately [13, E1–E3].

Prespecify same-sized valid evaluation regions and policies for zero denominators. ERUA currently assigns Dice, IoU and Boundary F1 of 1 to two empty masks and 0 to a single empty mask. Report valid empty-reference cases separately and distinguish them from unavailable or ungradable annotations. A test-set maximum over thresholds is an exploratory diagnostic. A fixed operating point selected on validation data provides the comparison score [2, 10, E2].

## 4. Examples of successful and unsuccessful segmentation

SSBC 2026 Figure 7 pairs well-segmented images with failures across three evaluation datasets. SSRBC 2023 Figure 6 shows submitted masks for identical MOBIUS inputs, and Sclera-Net Figures 5–6 show correct and incorrect SBVPI segmentations with labelled pixel errors. ERUA’s public-image smoke test provides a project example of skin leakage on a full image and visually better localisation with a tighter crop. For the ERUA panel, inspect reference and prediction overlays with FP and FN shown separately. Include examples with good global overlap and locally wrong anatomy [2, 3, 5, E4].

## 5. Failure modes, pigmentation and anatomical boundaries

Poor indoor lighting was a documented challenge in SSBC 2020. In SSBC 2026 §6.4, failures include eyelid and external occlusion, skin appearing brighter than sclera, poorly lit sclera and iris reflections entering the mask. OcularSeg discusses image noise, blur, occlusion, uneven illumination, low contrast and annotation defects in challenging data. Record these conditions alongside scores, and separate acquisition artefacts from reference errors [1, 3, 9].

Vitek et al. measured subgroup differences by iris colour, ethnicity and device [14]. The reviewed sources did not establish a benchmark for pixel-level preservation of independently annotated pigmented sclera. For ERUA, have qualified reviewers mark visible pigmented sclera as a subset R of the reference mask. Its regional Recall is the number of pixels in R also predicted as sclera, divided by the number of pixels in R. Record unavailable, empty and nonempty annotations separately. Record lighting and shadow separately from visible pigmentation [E1, E2].

Assess the limbus, lid margins and medial canthus separately. Report peri-limbal Recall and false inclusion in reviewed skin, eyelid and caruncle masks alongside Boundary F1. If localisation errors are important beyond the tolerance, predefine a directional or percentile boundary-distance measure with explicit units and empty-mask handling. Use inter-reviewer disagreement and downstream measurement sensitivity to justify the tolerance [10–12, E1, E2].

## 6. Published results, existing ERUA results and proposed criteria

**Published results.** Each row refers to its own dataset, submission and protocol. These figures are reference points for study design.

| Source and protocol | Reported results |
|---|---|
| SSBC 2020, MOBIUS, binary masks, Table 3 [1] | UNet-P F1 **0.868**. |
| SSRBC 2023, MOBIUS, binary masks, Table 3 [2] | Sclera-TransFuseCNN F1 **0.863213**, Precision **0.854184**, Recall **0.883867**, IoU **0.768490**. IGD-EyeMMS F1 **0.820630**, Precision **0.922743**, Recall **0.763570**, IoU **0.714149**. |
| SSBC 2026, harmonic-mean binary-mask F1 over MOBIUS, SMD+SLD and SynMOBIUS, Tables 3 and 4 [3] | Track 1 SAM2-UNet+FDA **0.870**. Track 2 R3-Ensemble **0.876**. |
| Sclera-TransFuse, in-dataset experiments reported in the 2023 authors’ poster [7] | UBIRIS.v2 F1 **94.53%**, IoU **89.69%**. MICHE-I F1 **93.80%**, IoU **88.41%**. Values were checked against the poster and could not be cross-checked against the proceedings full text. |
| Sclera-Net, UBIRIS.v2, Table 7 [5] | Mean F1 **90.56%**. |
| Lucio et al., authors’ subsets, author preprint abstract [4] | Best-configuration F-score **87.48%** on UBIRIS.v2 and **88.32%** on MICHE. |

**Existing ERUA results.** These are documented means over eight UBIPr test images. Boundary F1 uses a three-pixel source-resolution tolerance. The peri-limbal proxy uses reference sclera within five source-image pixels of the iris annotation. The panel has no reported pigmented-sclera measurement. Upstream subject overlap remains unverified [E1, E5].

| Input | Mask | Dice | IoU | Boundary F1 | Peri-limbal Recall |
|---|---|---:|---:|---:|---:|
| Full image | Raw | 0.334 | 0.214 | 0.090 | 0.660 |
| Full image | Cleaned | 0.305 | 0.205 | 0.085 | 0.418 |
| Padded eye crop | Raw | 0.630 | 0.462 | 0.200 | 0.803 |
| Padded eye crop | Cleaned | 0.645 | 0.478 | 0.219 | 0.803 |

**Proposed criteria.** Evaluate the candidate and a frozen baseline on identical held-out participants using the same input and annotation protocol. Use Dice and Boundary F1 as complementary primary measures. Use Precision, Recall and regional diagnostics to explain missed tissue and leakage, and include IoU for reporting compatibility. Summarise scores at participant level, report the numbers of participants and eligible images, and use paired estimates with participant-level uncertainty when the sample permits. Set any minimum meaningful gain or allowable loss before test evaluation, using annotation agreement, validation variability and effects on the intended pigmentation measurement. The published figures and the small ERUA panel provide context for that decision [10, 11, E1].

## 7. Recommendations and open questions

Prioritise a reviewed panel with enough cases across pigmentation, illumination and occlusion. Define the annotation and adjudication rules, the evaluation domain, the boundary tolerance and the aggregation before scoring. Preserve per-image scores and inspect the lowest-scoring cases as well as examples of anatomically wrong boundaries with high Dice. Freeze the test set and confirm checkpoint provenance independently of the ERUA split [10, 11, E1, E5].

Outstanding questions are whether the panel contains enough reviewed regional annotations, which boundary deviations materially affect the downstream colour measurement, and whether the exact TransFuse checkpoint overlaps with the test subjects. The review verified the available source tables and ERUA’s documented figures. Independent experimental replication remains outstanding.

## 8. Evaluation handoff checklist

Use this checklist to assemble the evidence for a baseline–candidate comparison under §3 and §6. The [evaluation panel protocol](evaluation-panel.md) defines the manifest and optional region columns, and the [baseline guide](transfuse-baseline.md) documents the inference and scoring commands.

- [ ] **Run record.** Save the repository revision, panel manifest revision, checkpoint identifiers and exact commands or configurations for both models. Record unresolved checkpoint provenance with the comparison.
- [ ] **Pairing and coverage.** Reconcile the expected test IDs with the prediction and score files for each model and each raw or cleaned variant. Record missing outputs and exclusions by ID and reason, and give the contributing counts for each regional metric.
- [ ] **Review evidence.** Link selected overlays to their per-image score rows and note the anatomical location and direction of each reviewed error. Include cases where the scores and visual review lead to different conclusions about mask quality.
- [ ] **Decision record.** Link the participant-level comparison and review notes to the criteria fixed before testing. Record whether each criterion was met or remains unresolved, and cite the evidence supporting that status.

## Bibliography

[1] Vitek, M., Das, A., Pourcenoux, Y., et al. (2020). SSBC 2020: Sclera Segmentation Benchmarking Competition in the Mobile Environment. *IEEE/IAPR International Joint Conference on Biometrics*, 1–10. [DOI](https://doi.org/10.1109/IJCB48548.2020.9304881) · [Author paper, Table 3](https://lmi.fe.uni-lj.si/wp-content/uploads/2020/11/IJCB_SSBC_2020.pdf#page=6).

[2] Das, A., Atreya, S., Mukherjee, A., Vitek, M., et al. (2023). Sclera Segmentation and Joint Recognition Benchmarking Competition: SSRBC 2023. *IEEE International Joint Conference on Biometrics*, 1–10. [DOI](https://doi.org/10.1109/IJCB57857.2023.10448601) · [Author paper](https://lmi.fe.uni-lj.si/wp-content/uploads/2023/09/CameraReady-233.pdf).

[3] Vitek, M., Premani, D. D., Das, A., et al. (2026). Label-Efficient Sclera Segmentation with Foundation Models: SSBC 2026. *IEEE/IAPR International Joint Conference on Biometrics*, 1–13. [Institutional copy](https://lmi.fe.uni-lj.si/wp-content/uploads/2026/09/IJCB_SSBC_2026.pdf).

[4] Lucio, D. R., Laroca, R., Severo, E., Britto, A. S., Jr., & Menotti, D. (2018). Fully Convolutional Networks and Generative Adversarial Networks Applied to Sclera Segmentation. *IEEE International Conference on Biometrics Theory, Applications and Systems*. [DOI](https://doi.org/10.1109/BTAS.2018.8698597) · [Author preprint](https://arxiv.org/abs/1806.08722).

[5] Naqvi, R. A., & Loh, W.-K. (2019). Sclera-Net: Accurate Sclera Segmentation in Various Sensor Images Based on Residual Encoder and Decoder Network. *IEEE Access, 7*, 98208–98227. [DOI](https://doi.org/10.1109/ACCESS.2019.2930593) · [Institutional record](https://sejong.elsevierpure.com/en/publications/sclera-net-accurate-sclera-segmentation-in-various-sensor-images-/).

[6] Wang, C., Wang, Y., Liu, Y., He, Z., He, R., & Sun, Z. (2020). ScleraSegNet: An Attention Assisted U-Net Model for Accurate Sclera Segmentation. *IEEE Transactions on Biometrics, Behavior, and Identity Science, 2*(1), 40–54. [DOI](https://doi.org/10.1109/TBIOM.2019.2962190) · [IEEE issue listing](https://ieee-biometrics.org/t-biom-articles-2020-q1-first-issue/).

[7] Li, H., Wang, C., Zhao, G., He, Z., Wang, Y., & Sun, Z. (2023). Sclera-TransFuse: Fusing Swin Transformer and CNN for Accurate Sclera Segmentation. *IEEE International Joint Conference on Biometrics*, 1–8. [IEEE record](https://ieeexplore.ieee.org/document/10448814) · [Authors’ poster](https://wylcasia.github.io/papers/IJCB2023-2-poster.pdf).

[8] Wang, C., Li, H., Zhang, Y., Zhao, G., Wang, Y., & Sun, Z. (2024). Sclera-TransFuse: Fusing Vision Transformer and CNN for Accurate Sclera Segmentation and Recognition. *IEEE Transactions on Biometrics, Behavior, and Identity Science, 6*(4), 575–590. [DOI](https://doi.org/10.1109/TBIOM.2024.3415484) · [Authors’ publication record](https://nlpr-sir.github.io/publication/wang-tbiom-2024-1/).

[9] Zhang, Y., Wang, C., Li, H., Sun, X., Tian, Q., & Zhao, G. (2024). OcularSeg: Accurate and Efficient Multi-Modal Ocular Segmentation in Non-Constrained Scenarios. *Electronics, 13*(10), 1967. [DOI](https://doi.org/10.3390/electronics13101967) · [Publisher full text](https://www.mdpi.com/2079-9292/13/10/1967).

[10] Maier-Hein, L., Reinke, A., Godau, P., et al. (2024). Metrics reloaded: recommendations for image analysis validation. *Nature Methods, 21*(2), 195–212. [DOI](https://doi.org/10.1038/s41592-023-02151-z).

[11] Reinke, A., Tizabi, M. D., Baumgartner, M., et al. (2024). Understanding metric-related pitfalls in image analysis validation. *Nature Methods, 21*(2), 182–194. [DOI](https://doi.org/10.1038/s41592-023-02150-0).

[12] Perazzi, F., Pont-Tuset, J., McWilliams, B., Van Gool, L., Gross, M., & Sorkine-Hornung, A. (2016). A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation. *IEEE Conference on Computer Vision and Pattern Recognition*, 724–732. [DOI](https://doi.org/10.1109/CVPR.2016.85) · [Original paper, §4](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Perazzi_A_Benchmark_Dataset_CVPR_2016_paper.pdf#page=4).

[13] Golob, O., Peer, P., & Vitek, M. (2020). Semi-automated correction of MOBIUS eye region annotations. *Proceedings of the International Electrotechnical and Computer Science Conference*, 344–347. [Original paper and proceedings record](https://www.dlib.si/details/URN:NBN:SI:DOC-5LELWKCZ).

[14] Vitek, M., Das, A., Lucio, D. R., et al. (2023). Exploring Bias in Sclera Segmentation Models: A Group Evaluation Approach. *IEEE Transactions on Information Forensics and Security, 18*, 190–205. [DOI](https://doi.org/10.1109/TIFS.2022.3216468).

**ERUA project evidence, revision `8db471f`.** [E1] [docs/evaluation-panel.md, lines 5–46](https://github.com/Dilyannn/project-ERUA-NBU/blob/8db471f/docs/evaluation-panel.md#L5-L46). [E2] [src/image_model/evaluation.py, lines 18–145](https://github.com/Dilyannn/project-ERUA-NBU/blob/8db471f/src/image_model/evaluation.py#L18-L145). [E3] [src/image_model/segmentation.py, lines 80–160](https://github.com/Dilyannn/project-ERUA-NBU/blob/8db471f/src/image_model/segmentation.py#L80-L160). [E4] [docs/transfuse-baseline.md, lines 47–49](https://github.com/Dilyannn/project-ERUA-NBU/blob/8db471f/docs/transfuse-baseline.md#L47-L49). [E5] [docs/ubiris-dataset.md, lines 199–207](https://github.com/Dilyannn/project-ERUA-NBU/blob/8db471f/docs/ubiris-dataset.md#L199-L207).
