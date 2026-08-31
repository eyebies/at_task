# Addressing Face Recognition Disparities in African Populations Through Demographic Threshold Calibration"

## Objective
This study evaluates demographic performance differences in a FaceNet-based face verification system using the Balanced Faces in the Wild (BFW) verification protocol. The primary objective is to determine whether demographic/class-specific decision thresholds can improve face-verification performance compared with using a single global threshold for all demographic groups. The analysis focuses on the Black Female (BF) and White Male (WM) BFW subgroups.

---

## Data and Face Recognition Pipeline
* **Dataset:** Balanced Faces in the Wild (BFW)
* **Evaluated Subgroups:** Black Female (BF) and White Male (WM)
* **Face Detection and Alignment:** MTCNN (Multi-task Cascaded Convolutional Networks)
* **Face Embedding:** FaceNet / InceptionResnetV1 pretrained on VGGFace2

For every image, MTCNN detects and aligns the face. FaceNet then extracts a 512-dimensional facial embedding. The embedding is L2 normalized and cosine similarity is calculated between the embeddings of each verification pair. The BFW verification protocol is used to construct genuine and impostor verification pairs and evaluate the resulting match scores.

### Data Used
* **Total BFW verification pairs:** 923,898
* **Black Female pairs:** 64,840
* **White Male pairs:** 64,994
* **Successfully computed verification scores:**
  * **Black Female:** 63,715 pairs | Genuine: 29,818 | Impostor: 33,897
  * **White Male:** 64,427 pairs | Genuine: 30,049 | Impostor: 34,378
  
*(Pairs for which the required FaceNet feature was unavailable were excluded from score computation.)*

---

## Experimental Design
A 2-fold cross-validation procedure was used. For each fold:
* **50% of the verification pairs:** Development set used for threshold selection
* **50% of the verification pairs:** Held-out test set used only for final evaluation

Thresholds were therefore never learned from the held-out test data. Three decision strategies were evaluated:
1. **GLOBAL THRESHOLD:** One threshold is applied to both BF and WM.
2. **BF-SPECIFIC THRESHOLD:** A threshold is learned from BF development pairs and applied to BF.
3. **WM-SPECIFIC THRESHOLD:** A threshold is learned from WM development pairs and applied to WM.

### Threshold Selection
Threshold selection is performed on the development partition. The primary threshold-selection objective is to maximize balanced accuracy:

$$\text{Balanced Accuracy} = \frac{\text{TAR} + \text{TNR}}{2}$$

Where:
* $\text{TAR} = \text{True Acceptance Rate}$
* $\text{TNR} = \text{True Rejection Rate}$
* $\text{FAR} = \text{False Acceptance Rate}$
* $\text{FRR} = \text{False Rejection Rate}$

This avoids optimizing only raw accuracy and provides a better measure when genuine and impostor verification errors need to be considered together. No hard-coded threshold such as 0.4 is used. The threshold is learned independently in each fold and then applied to the corresponding held-out test fold.

---

## Cross-Validated Class-Specific Performance

### Black Female (BF)
* **Threshold:** 0.4784
* **Accuracy:** 0.9194
* **F1 Score:** 0.9121
* **TAR:** 0.8942
* **FAR:** 0.0585
* **FRR:** 0.1058
* **Balanced Accuracy:** 0.9179
* **AUC:** 0.9722

### White Male (WM)
* **Threshold:** 0.3743
* **Accuracy:** 0.9500
* **F1 Score:** 0.9456
* **TAR:** 0.9324
* **FAR:** 0.0346
* **FRR:** 0.0676
* **Balanced Accuracy:** 0.9489
* **AUC:** 0.9883

---

## Comprehensive Performance and Comparison Table

| Subgroup / Metric | Global Threshold | Class-Specific Thresholds | Change / Improvement |
| :--- | :--- | :--- | :--- |
| **Black Female (BF) Accuracy** | 91.13% | 91.94% | +0.81 pp |
| **Black Female (BF) F1 Score** | 90.71% | 91.21% | +0.50 pp |
| **Black Female (BF) TAR** | 92.46% | 89.42% | -3.04 pp |
| **Black Female (BF) FAR** | 10.04% | 5.85% | -4.19 pp |
| **Black Female (BF) Balanced Acc.** | 91.21% | 91.79% | +0.58 pp |
| **White Male (WM) Accuracy** | 93.90% | 95.00% | +1.10 pp |
| **White Male (WM) F1 Score** | 93.11% | 94.56% | +1.45 pp |
| **White Male (WM) TAR** | 88.37% | 93.24% | +4.87 pp |
| **White Male (WM) FAR** | 1.26% | 3.46% | +2.20 pp |
| **White Male (WM) Balanced Acc.** | 93.55% | 94.89% | +1.34 pp |
| **Overall Accuracy** | 92.52% | 93.48% | +0.96 pp |
| **Overall F1 Score** | 91.87% | 92.90% | +1.03 pp |
| **Overall Balanced Accuracy** | 92.39% | 93.35% | +0.96 pp |
| **Accuracy Gap (BF vs. WM)** | 0.0277 | 0.0306 | +0.0029 gap |
| **F1 Gap (BF vs. WM)** | 0.0241 | 0.0335 | +0.0094 gap |
| **TAR Gap (BF vs. WM)** | 0.0410 | 0.0382 | -0.0028 gap |
| **FAR Gap (BF vs. WM)** | 8.78 pp | 2.39 pp | -6.39 pp (~72.8% reduction) |
| **Balanced Accuracy Gap** | 0.0234 | 0.0310 | +0.0076 gap |

---

## Important Observation
Class-specific thresholds improve the primary recognition metrics for both evaluated groups.

* **For BF:**
  * **Accuracy:** $91.13\% \rightarrow 91.94\%$
  * **F1:** $90.71\% \rightarrow 91.21\%$
  * **FAR:** $10.04\% \rightarrow 5.85\%$
  * **Balanced Accuracy:** $91.21\% \rightarrow 91.79\%$

* **For WM:**
  * **Accuracy:** $93.90\% \rightarrow 95.00\%$
  * **F1:** $93.11\% \rightarrow 94.56\%$
  * **TAR:** $88.37\% \rightarrow 93.24\%$
  * **Balanced Accuracy:** $93.55\% \rightarrow 94.89\%$

Thus, the benefit of class-specific thresholds is not limited to reducing a fairness statistic. The actual verification performance of both subgroups improves.

---

## BF/WM Disparity
Disparity is treated as a secondary diagnostic rather than the primary optimization objective.

* **Global Threshold Disparities:**
  * Accuracy gap: 0.0277
  * F1 gap: 0.0241
  * TAR gap: 0.0410
  * FAR gap: 0.0878
  * Balanced Accuracy gap: 0.0234

* **Class-Specific Thresholds Disparities:**
  * Accuracy gap: 0.0306
  * F1 gap: 0.0335
  * TAR gap: 0.0382
  * FAR gap: 0.0239
  * Balanced Accuracy gap: 0.0310

The largest fairness improvement is observed in FAR disparity:
* **FAR disparity:** $8.78$ percentage points $\rightarrow 2.39$ percentage points
* **Reduction:** approximately $72.8\%$

TAR disparity changes only modestly ($4.10$ percentage points $\rightarrow 3.82$ percentage points). Therefore, the class-specific thresholds substantially reduce false-acceptance disparity while simultaneously improving the overall recognition metrics.

---

## Interpretation
The learned thresholds are substantially different:
* $\text{BF threshold} \approx 0.478$
* $\text{WM threshold} \approx 0.374$

This indicates that the similarity-score distributions and operating characteristics differ between the two demographic subgroups. A single global threshold imposes the same decision boundary on both groups, even though the score distributions are different. Consequently, the same threshold can result in substantially different FAR, TAR, and FRR values.

Class-specific threshold calibration allows each subgroup to operate at a decision boundary better suited to its observed development-set score distribution. The results therefore support the hypothesis that demographic/class-specific thresholds can be preferable to a single global threshold for a pretrained face-recognition system exhibiting subgroup-dependent score distributions.

---

## Relation to BFW and Existing Bias Research
The experiment follows the motivation of the Balanced Faces in the Wild (BFW) research and its publicly available evaluation framework.
* BFW repository: [https://github.com/visionjo/facerec-bias-bfw](https://github.com/visionjo/facerec-bias-bfw)
* BFW threshold-learning/evaluation code: [https://github.com/visionjo/facerec-bias-bfw/tree/master/code](https://github.com/visionjo/facerec-bias-bfw/tree/master/code)

The analysis is also related to the work: *"Quantifying Bias in a Face Verification System"* ([https://www.mdpi.com/2813-0324/3/1/6](https://www.mdpi.com/2813-0324/3/1/6)), which provides additional motivation for explicitly measuring demographic performance differences in face-verification systems.

A related and influential study is *"Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification"* ([https://proceedings.mlr.press/v81/buolamwini18a.html](https://proceedings.mlr.press/v81/buolamwini18a.html)), which demonstrated that facial-analysis systems can exhibit substantial performance differences across demographic groups, motivating evaluation beyond aggregate accuracy.

---

## Key Conclusion
The main finding of this experiment is that a single global threshold is not necessarily the optimal decision rule for all demographic groups. For the FaceNet + MTCNN system evaluated on BFW:

* **Global Threshold:** Overall Accuracy = $92.52\%$ | Overall F1 = $91.87\%$ | Overall Balanced Accuracy = $92.39\%$
* **Class-Specific Thresholds:** Overall Accuracy = $93.48\%$ | Overall F1 = $92.90\%$ | Overall Balanced Accuracy = $93.35\%$

Class-specific thresholding therefore produces:
* $+0.96$ percentage points overall accuracy
* $+1.03$ percentage points overall F1
* $+0.96$ percentage points overall balanced accuracy

...while also reducing the BF/WM FAR disparity ($8.78 \rightarrow 2.39$ percentage points). The result suggests that demographic/class-specific threshold calibration can provide a practical improvement in face-verification performance when the underlying pretrained model produces different score distributions across demographic groups.

---

## Limitations and Future Work
Threshold calibration changes the decision boundary but does not change the underlying FaceNet representation. Therefore, it should be considered a calibration/bias-mitigation technique, rather than a complete solution to demographic bias.

Future work should investigate:
* Skin-tone and color normalization.
* Illumination normalization.
* Improved face detection and alignment.
* Image-quality enhancement.
* GAN-based preprocessing/enhancement.
* Demographically balanced training or fine-tuning.
* Score calibration methods.
* Evaluation across all BFW demographic subgroups.
* Repeated cross-validation and statistical confidence intervals.

Preprocessing approaches such as GAN-based enhancement or color normalization may be explored to determine whether some of the observed demographic effects originate from illumination, skin tone, image quality, or other image-level factors. These approaches should be evaluated carefully to ensure that improving one demographic group does not introduce new artifacts or disparities.

---

## Final Takeaway
For this BFW FaceNet experiment, class-specific thresholding provides a better overall verification operating point than a single global threshold. The most important result is the improvement in actual recognition performance:
* **Overall Accuracy:** $92.52\% \rightarrow 93.48\%$
* **Overall F1:** $91.87\% \rightarrow 92.90\%$
* **Overall Balanced Accuracy:** $92.39\% \rightarrow 93.35\%$

Both BF and WM improve in important subgroup-level metrics. At the same time, FAR disparity decreases substantially ($8.78$ percentage points $\rightarrow 2.39$ percentage points). The findings support further investigation of demographic/class-specific thresholding as a practical calibration strategy for face-verification systems, particularly when the underlying model exhibits subgroup-dependent score distributions.