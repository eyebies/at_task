Run :
pip install -r requirements.txt
python3 task_1.py --input test_images/cropped_scanned_86_generated.photos_v3_0943967_0949600_0083255.jpg

Overview


We follow the approach described in Identity Documents Image Quality Assessment, where the overall identity document quality is defined as a weighted combination of the face quality score and the document quality score [1]. This is a quick prototype developed in less than a day using existing state-of-the-art models. Current implementation uses separate models to estimate overall face quality and document quaslity. However, these scores do not directly measure the two downstream tasks we ultimately care about face embedding quality and field extraction quality. Ideally, we would train a single lightweight regressor that directly predicts the overall quality of an identity document image while jointly capturing its impact on face recognition and field extraction. This would eliminate the need for separate quality models and make the solution more suitable for deployment on low-end edge devices such as mobile phones.

Current Approach
We use state-of-the-art models to compute the face quality and document quality scores.

* Face Quality: We use eDifFIQA: Towards Efficient Face Image Quality Assessment based on Denoising Diffusion Probabilistic Models [2].
* Document Quality: We use DeQA-Doc: Adapting DeQA-Score to Document Image Quality Assessment [4].
* Test Data: The test image is sourced from the Synthetic Finland IDNet 2025 dataset [5].

The current implementation should be considered a rapid proof of concept, rather than a production-ready quality assessment model.

Next Steps
The next step is to fine-tune the quality assessment models on identity-document-specific data, including documents with black/obscured faces and other realistic image degradations. The ground-truth quality score should be tied directly to downstream task performance:

1. Field Extraction Quality
Starting with a pristine identity document image, we can progressively degrade its quality by introducing realistic distortions such as Noise, Blur, Geometric distortion, Bleeding, Shadows ,Other document-specific artifacts
A document augmentation library such as Augraphy [6] can be used to generate these degradations. For each degraded image, we measure the resulting field extraction accuracy. This provides a task-oriented ground-truth quality score for document information extraction.
2. Face Recognition Quality
Similarly, we can degrade the face region and measure how much the face embedding changes relative to the embedding generated from the pristine image. The embedding distance between the pristine and degraded images can then be used as a proxy for face recognition quality.
3. Overall Quality Score
The field extraction accuracy and face recognition quality can then be combined to produce a single overall identity document quality score. This score can serve as the training target for a lightweight regression model.
4. Lightweight Edge Model
Finally, we can train a lightweight model [7] to directly regress the overall identity document quality from the input image.

The goal is to have a single compact model that:

* Captures both face recognition and field extraction quality.
* Directly predicts task-oriented document quality.
* Avoids maintaining separate quality models for face and document assessment.
* Is efficient enough to run on low-end edge devices such as mobile phones.

This approach should provide a more meaningful quality metricå because the predicted score is directly aligned with the performance of the downstream face recognition and field extraction tasks, rather than relying solely on generic image-quality measures.

References
[1] Identity Documents Image Quality Assessment
    https://eurasip.org/Proceedings/Eusipco/Eusipco2022/pdfs/0001017.pdf
[2] eDifFIQA: Towards Efficient Face Image Quality Assessment based on Denoising Diffusion Probabilistic Models
    https://github.com/LSIbabnikz/eDifFIQA
[3] UniFace — Quality Assessment
    https://yakhyo.github.io/uniface/modules/quality/
[4] DeQA-Doc: Adapting DeQA-Score to Document Image Quality Assessment
    https://huggingface.co/mapo80/DeQA-Doc-Overall
[5] Synthetic Finland IDNet 2025
    https://huggingface.co/datasets/cactuslab/IDNet-2025
[6] Augraphy — Document Image Augmentation Library
    https://github.com/sparkfish/augraphy
[7] PaddleOCR Quality — ONNX
    https://huggingface.co/efwfe/paddleocr-quality-onnx
