#!/usr/bin/env python3

import os
import re
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    BitsAndBytesConfig,
)

from peft import PeftModel


# ============================================================
# CONFIG
# ============================================================

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

IMAGE_DIR = Path("test_images/")

# CHANGE THIS if your epoch-1 adapter is somewhere else.
ADAPTER_DIR = Path("epoch_2")

OUTPUT_DIR = Path("output")

NUM_IMAGES = 20

MAX_NEW_TOKENS = 16

SEED = 42

PROMPT = (
    "Estimate document quality from 0 to 100. "
    "Return only: quality: <integer>"
)


# ============================================================
# ENVIRONMENT
# ============================================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(image_path: Path):
    """
    Same preprocessing used during training.
    """

    image = Image.open(image_path).convert("RGB")

    width, height = image.size

    target_width = 1024
    target_height = 512

    scale = min(
        target_width / width,
        target_height / height,
    )

    new_width = max(
        1,
        int(round(width * scale)),
    )

    new_height = max(
        1,
        int(round(height * scale)),
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new(
        "RGB",
        (target_width, target_height),
        (0, 0, 0),
    )

    offset_x = (
        target_width - new_width
    ) // 2

    offset_y = (
        target_height - new_height
    ) // 2

    canvas.paste(
        image,
        (offset_x, offset_y),
    )

    return canvas


# ============================================================
# EXTRACT SCORE
# ============================================================

def extract_quality(text):
    """
    Extract:

        quality: 87

    from model output.
    """

    match = re.search(
        r"quality\s*[:=]\s*(\d{1,3})",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        value = int(match.group(1))
        return max(0, min(100, value))

    # Fallback: look for any integer.
    numbers = re.findall(
        r"\b\d{1,3}\b",
        text,
    )

    if numbers:
        value = int(numbers[-1])

        if 0 <= value <= 100:
            return value

    return None


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("=" * 80)
    print("LOADING MODEL")
    print("=" * 80)

    print("Base model:")
    print(MODEL_ID)

    print()
    print("LoRA adapter:")
    print(ADAPTER_DIR.resolve())

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist:\n"
            f"{ADAPTER_DIR.resolve()}"
        )

    processor = AutoProcessor.from_pretrained(
        MODEL_ID
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base_model = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config,
    )

    print()
    print("Loading LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_DIR,
    )

    model.eval()

    print()
    print("Model loaded successfully.")

    return model, processor


# ============================================================
# PREDICT ONE IMAGE
# ============================================================

def predict_image(
    model,
    processor,
    image_path,
):

    image = prepare_image(
        image_path
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": PROMPT,
                },
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=prompt,
        images=[[image]],
        return_tensors="pt",
    )

    # --------------------------------------------------------
    # Put tensors on the model device.
    # --------------------------------------------------------

    device = next(
        model.parameters()
    ).device

    inputs = {
        key: value.to(device)
        if torch.is_tensor(value)
        else value
        for key, value in inputs.items()
    }

    # --------------------------------------------------------
    # Generate.
    # --------------------------------------------------------

    with torch.inference_mode():

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

    input_length = inputs[
        "input_ids"
    ].shape[1]

    generated_ids = generated_ids[
        :,
        input_length:
    ]

    output = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0].strip()

    score = extract_quality(
        output
    )

    return score, output


# ============================================================
# FONT
# ============================================================

def get_font(size):

    # Try common Linux fonts first.
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]

    for path in font_paths:

        if Path(path).exists():

            return ImageFont.truetype(
                path,
                size,
            )

    # PIL default font fallback.
    return ImageFont.load_default()


# ============================================================
# DRAW PREDICTION
# ============================================================

def draw_prediction(
    image,
    score,
):

    image = image.copy()

    draw = ImageDraw.Draw(
        image
    )

    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    if score is None:

        text = "Predicted quality: UNKNOWN"

    else:

        text = (
            f"Predicted quality: {score}"
        )

    # Large, visible font.
    font_size = max(
        32,
        image.width // 25,
    )

    font = get_font(
        font_size
    )

    # --------------------------------------------------------
    # Calculate text box.
    # --------------------------------------------------------

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    text_width = (
        bbox[2] - bbox[0]
    )

    text_height = (
        bbox[3] - bbox[1]
    )

    margin = 20

    # --------------------------------------------------------
    # Put a white banner at the top.
    # --------------------------------------------------------

    banner_height = (
        text_height
        + margin * 2
    )

    draw.rectangle(
        [
            0,
            0,
            image.width,
            banner_height,
        ],
        fill=(255, 255, 255),
    )

    # --------------------------------------------------------
    # Draw black text.
    # --------------------------------------------------------

    x = (
        image.width
        - text_width
    ) // 2

    y = margin

    draw.text(
        (x, y),
        text,
        fill=(0, 0, 0),
        font=font,
    )

    return image


# ============================================================
# MAIN
# ============================================================

def main():

    random.seed(
        SEED
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Find images.
    # --------------------------------------------------------

    image_files = sorted(
        [
            p
            for p in IMAGE_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower()
            in {
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
            }
        ]
    )

    if not image_files:

        raise RuntimeError(
            f"No images found in "
            f"{IMAGE_DIR.resolve()}"
        )

    # --------------------------------------------------------
    # Random 10.
    # --------------------------------------------------------

    count = min(
        NUM_IMAGES,
        len(image_files),
    )

    selected = random.sample(
        image_files,
        count,
    )

    print()
    print("=" * 80)
    print("INFERENCE")
    print("=" * 80)

    print(
        f"Found {len(image_files)} images."
    )

    print(
        f"Running inference on {count} random images."
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Load model.
    # --------------------------------------------------------

    model, processor = load_model()

    # --------------------------------------------------------
    # Run.
    # --------------------------------------------------------

    results = []

    for index, image_path in enumerate(
        selected,
        1,
    ):

        print()
        print(
            f"[{index}/{count}] "
            f"{image_path.name}"
        )

        try:

            score, raw_output = predict_image(
                model,
                processor,
                image_path,
            )

            # ------------------------------------------------
            # Load ORIGINAL image for output.
            #
            # The prediction is written onto the original
            # image, not the 1024x512 training canvas.
            # ------------------------------------------------

            original = Image.open(
                image_path
            ).convert("RGB")

            annotated = draw_prediction(
                original,
                score,
            )

            output_path = (
                OUTPUT_DIR /
                image_path.name
            )

            annotated.save(
                output_path
            )

            print(
                "Prediction:",
                raw_output,
            )

            print(
                "Parsed score:",
                score,
            )

            print(
                "Saved:",
                output_path,
            )

            results.append(
                {
                    "filename": image_path.name,
                    "score": score,
                    "raw": raw_output,
                    "output": str(output_path),
                }
            )

        except Exception as exc:

            print(
                "ERROR:",
                repr(exc),
            )

            results.append(
                {
                    "filename": image_path.name,
                    "score": None,
                    "raw": f"ERROR: {exc}",
                    "output": None,
                }
            )

    # --------------------------------------------------------
    # Summary file.
    # --------------------------------------------------------

    results_file = (
        OUTPUT_DIR /
        "results.txt"
    )

    with open(
        results_file,
        "w",
        encoding="utf-8",
    ) as f:

        for result in results:

            f.write(
                f"{result['filename']}\t"
                f"prediction={result['score']}\t"
                f"raw={result['raw']}\n"
            )

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(
        "Annotated images:"
    )

    print(
        OUTPUT_DIR.resolve()
    )

    print()
    print(
        "Results:"
    )

    print(
        results_file.resolve()
    )

    print()

    for result in results:

        print(
            f"{result['filename']}"
            f" -> "
            f"{result['score']}"
        )


if __name__ == "__main__":
    main()

