# DOCUMENT QUALITY ESTIMATION WITH SMOLVLM

This repository provides an end-to-end pipeline for training and evaluating a vision-language model to assess document image degradation. By leveraging SmolVLM-500M-Instruct, the system evaluates document visual fidelity, returning a normalized quality score between 0 and 100.

## DATASET OVERVIEW
The experiments are built upon the IDNet-2025 Finland dataset. 
Dataset Link: https://huggingface.co/datasets/cactuslab/IDNet-2025

##DEGRADATION METHODOLOGY
- Iterative Corruption: Ground-truth images are systematically degraded using alternating passes of noise addition and blurring filters.
- Proportional Scoring: Each iteration increases distortion linearly. The iteration count directly maps to a ground-truth quality metric where pristine documents score 100 and heavily degraded variants scale down toward 0.
- Why SmolVLM?: SmolVLM handles both dense document text and layout imagery within a compact 500M parameter footprint, making it ideal for edge deployments and rapid fine-tuning via Parameter-Efficient Fine-Tuning (PEFT/LoRA).

## REPOSITORY LAYOUT
- smolvlm_quality_output/: Stores trained model weights and LoRA adapters (e.g., epoch_2).
- inference.py: Evaluates random samples from a test directory, extracts integer scores via regular expressions, and saves annotated visual outputs alongside a summary log (results.txt).

## QUICK START
1. Place evaluation images into quality_exp/test_images/.
2. Configure path variables inside the inference script.
3. Execute the evaluation pipeline:
   python inference.py

The script automatically processes images, overlays the predicted quality badge onto a white banner at the top of each output file, and logs results for review.
