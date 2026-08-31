import multiprocessing as mp
import os
import random
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
INPUT_FOLDER = Path("./images")  # Folder containing original images
OUTPUT_FOLDER = Path("./degraded_dataset")  # Folder to save processed images
GT_FILE = OUTPUT_FOLDER / "gt.txt"

TARGET_WIDTH = 1024  # Columns
TARGET_HEIGHT = 512  # Rows
TOTAL_ITERATIONS = 100  # Set to 100 so quality scores naturally map from 100 down to 0
TOTAL_IMAGES_TO_PICK = 500  # Pick 500 random images
SAMPLES_PER_IMAGE = 10  # 10 random degradations per image
BLUR_KSIZE = 3  # Mild kernel size

# Create output directory
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# RESIZE FUNCTION (Height: 512, Width: 1024 with padding)
# ------------------------------------------------------------
def prepare_image(image_path: Path) -> np.ndarray:
    """Resizes image to 1024x512 with aspect ratio padding."""
    pil_img = Image.open(image_path).convert("RGB")
    width, height = pil_img.size

    # Compute scale factor
    scale = min(TARGET_WIDTH / width, TARGET_HEIGHT / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    # Resize image
    pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Pad onto black canvas of 1024x512
    canvas = Image.new("RGB", (TARGET_WIDTH, TARGET_HEIGHT), (0, 0, 0))
    offset_x = (TARGET_WIDTH - new_w) // 2
    offset_y = (TARGET_HEIGHT - new_h) // 2
    canvas.paste(pil_img, (offset_x, offset_y))

    # Convert to RGB numpy float32 [0.0, 1.0]
    return np.array(canvas, dtype=np.float32) / 255.0


# ------------------------------------------------------------
# DEGRADATION PIPELINE (Milder parameters over 100 steps)
# ------------------------------------------------------------
def run_100_step_degradation(img_float: np.ndarray):
    """Generates 100 mild degradation steps."""
    history = [img_float.copy()]
    current_img = img_float.copy()
    ksize = (BLUR_KSIZE, BLUR_KSIZE)

    for step in range(1, TOTAL_ITERATIONS):
        # 1. Soft blur (sigmaX set to 0.3 for slow accumulating blur)
        blurred = cv2.GaussianBlur(current_img, ksize, sigmaX=0.5)

        # 2. Add mild progressive noise (max noise sigma capped at 0.015)
        sigma_noise = 0.005 + (step / TOTAL_ITERATIONS) * 0.01
        noise = np.random.normal(0, sigma_noise, blurred.shape)

        # 3. Accumulate state
        current_img = np.clip(blurred + noise, 0.0, 1.0)
        history.append(current_img.copy())

    return history


# ------------------------------------------------------------
# PARALLEL WORKER FUNCTION
# ------------------------------------------------------------
def process_single_image(img_path: Path):
    """Worker function to process one image and return GT entries."""
    base_name = img_path.stem
    gt_entries = []

    # 1. Load and resize to 1024 cols x 512 rows
    img_float = prepare_image(img_path)

    # 2. Run full 100 degradation steps
    history = run_100_step_degradation(img_float)

    # 3. Pick 10 random steps from 100 iterations (without replacement)
    random_steps = sorted(
        random.sample(range(TOTAL_ITERATIONS), SAMPLES_PER_IMAGE)
    )

    for idx, step in enumerate(random_steps, start=1):
        degraded_img = history[step]

        # Quality Score ranges from 100 (cleanest at step 0) to 0 (step 99)
        quality_score = int(round(100 * (1 - step / (TOTAL_ITERATIONS - 1))))

        # File output name: image_name_degraded_i.png
        out_filename = f"{base_name}_degraded_{idx}.png"
        out_path = OUTPUT_FOLDER / out_filename

        # Save image (Convert back to BGR uint8 [0-255])
        img_bgr = cv2.cvtColor(
            (degraded_img * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        cv2.imwrite(str(out_path), img_bgr)

        # Format entry: image_name quality
        gt_entries.append(f"{out_filename} {quality_score}")

    return gt_entries


# ------------------------------------------------------------
# MAIN EXECUTION WITH MULTIPROCESSING
# ------------------------------------------------------------
def generate_dataset_parallel():
    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    all_image_paths = [
        p
        for p in INPUT_FOLDER.glob("*")
        if p.suffix.lower() in valid_extensions
    ]

    if not all_image_paths:
        print(f"No images found in {INPUT_FOLDER.resolve()}")
        return

    # Select up to TOTAL_IMAGES_TO_PICK random images
    num_to_pick = min(TOTAL_IMAGES_TO_PICK, len(all_image_paths))
    selected_image_paths = random.sample(all_image_paths, num_to_pick)

    num_cpus = mp.cpu_count()
    print(
        f"Selected {len(selected_image_paths)} source images. Processing across {num_cpus} CPU cores..."
    )

    all_gt_entries = []

    # Process images in parallel using multiprocessing Pool
    with mp.Pool(processes=num_cpus) as pool:
        results = pool.map(process_single_image, selected_image_paths)

    # Flatten results
    for gt_list in results:
        all_gt_entries.extend(gt_list)

    # Write unified ground truth file
    with open(GT_FILE, "w") as f:
        f.write("\n".join(all_gt_entries))

    print(
        f"\nDone! Generated {len(all_gt_entries)} degraded images (10 samples per image)."
    )
    print(f"Ground truth saved to: {GT_FILE.resolve()}")


if __name__ == "__main__":
    generate_dataset_parallel()
