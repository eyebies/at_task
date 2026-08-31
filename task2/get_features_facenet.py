import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm
from facenet_pytorch import MTCNN, InceptionResnetV1


# ============================================================
# CONFIGURATION
# ============================================================

# BFW verification table
CSV_PATH = "../bfw-datatable.csv"

# Root directory containing the ORIGINAL / NON-CROPPED faces
#
# Example:
# /data/BFW/
#
# The CSV contains paths such as:
# black_females/n000009/0010_01.jpg
#
# so the script will look for:
# /data/BFW/black_females/n000009/0010_01.jpg
IMAGE_ROOT = "/home/lonewolf/Downloads/BFW-Release/non_cropped/bfw-faces-noncrop/Users/jrobby/bfw/uncropped-face-samples/"

# Where the FaceNet embeddings will be stored
FEATURE_ROOT = "bfw_facenet_features"

# Failed detections will be saved here
FAILED_FILE = os.path.join(
    FEATURE_ROOT,
    "failed_images.csv"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD BFW VERIFICATION TABLE
# ============================================================

df = pd.read_csv(CSV_PATH)

print("\nLoaded BFW table")
print("Total pairs:", len(df))


# ============================================================
# SELECT BLACK FEMALE / WHITE FEMALE PAIRS
# ============================================================
print(df.head)

bf_pairs = df[
    (df["att1"] == "black_females") &
    (df["att2"] == "black_females")
].copy()

wf_pairs = df[
    (df["att1"] == "white_males") &
    (df["att2"] == "white_males")
].copy()

print("Black Female pairs:", len(bf_pairs))
print("White male pairs:", len(wf_pairs))


# ============================================================
# GET UNIQUE IMAGE PATHS
# ============================================================

bf_images = set(
    bf_pairs["p1"].tolist()
    + bf_pairs["p2"].tolist()
)

wf_images = set(
    wf_pairs["p1"].tolist()
    + wf_pairs["p2"].tolist()
)

print("\nUnique Black Female images:", len(bf_images))
print("Unique White Female images:", len(wf_images))

all_images = [
    ("BF", p) for p in bf_images
] + [
    ("WF", p) for p in wf_images
]

print("Total unique images:", len(all_images))


# ============================================================
# INITIALIZE MTCNN
# ============================================================

mtcnn = MTCNN(
    image_size=160,
    margin=0,
    keep_all=False,
    post_process=True,
    device=device
)


# ============================================================
# INITIALIZE FACENET
# ============================================================

facenet = (
    InceptionResnetV1(
        pretrained="vggface2"
    )
    .eval()
    .to(device)
)


# ============================================================
# EMBEDDING FUNCTION
# ============================================================

@torch.no_grad()
def extract_embedding(image_path):

    # --------------------------------------------------------
    # Load original non-cropped image
    # --------------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    # --------------------------------------------------------
    # MTCNN face detection + alignment
    #
    # Output:
    # [3, 160, 160]
    # --------------------------------------------------------

    face = mtcnn(image)

    if face is None:
        return None

    # --------------------------------------------------------
    # Add batch dimension
    #
    # [3,160,160]
    #       ↓
    # [1,3,160,160]
    # --------------------------------------------------------

    face = face.unsqueeze(0).to(device)

    # --------------------------------------------------------
    # FaceNet
    #
    # [1,3,160,160]
    #       ↓
    # [1,512]
    # --------------------------------------------------------

    embedding = facenet(face)

    # --------------------------------------------------------
    # L2 normalize
    # --------------------------------------------------------

    embedding = F.normalize(
        embedding,
        p=2,
        dim=1
    )

    # --------------------------------------------------------
    # CPU NumPy float32
    # --------------------------------------------------------

    embedding = (
        embedding
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    return embedding


# ============================================================
# PROCESS IMAGES
# ============================================================

failed = []

num_processed = 0
num_skipped = 0


for group, relative_path in tqdm(
    all_images,
    desc="Extracting FaceNet features"
):

    # --------------------------------------------------------
    # Original image
    # --------------------------------------------------------

    image_path = os.path.join(
        IMAGE_ROOT,
        relative_path
    )

    # --------------------------------------------------------
    # Output feature path
    #
    # Example:
    #
    # BF/
    #   black_females/
    #       n000009/
    #           0010_01.npy
    # --------------------------------------------------------

    feature_path = os.path.join(
        FEATURE_ROOT,
        group,
        os.path.splitext(relative_path)[0] + ".npy"
    )

    os.makedirs(
        os.path.dirname(feature_path),
        exist_ok=True
    )

    # --------------------------------------------------------
    # Skip existing feature
    # --------------------------------------------------------

    if os.path.exists(feature_path):

        num_skipped += 1
        continue

    # --------------------------------------------------------
    # Check original image exists
    # --------------------------------------------------------

    if not os.path.exists(image_path):

        failed.append({
            "group": group,
            "image": relative_path,
            "reason": "image_not_found"
        })

        continue

    # --------------------------------------------------------
    # Extract embedding
    # --------------------------------------------------------

    try:

        embedding = extract_embedding(
            image_path
        )

        if embedding is None:

            failed.append({
                "group": group,
                "image": relative_path,
                "reason": "no_face_detected"
            })

            continue

        # ----------------------------------------------------
        # Save ONE .npy per image
        # ----------------------------------------------------

        np.save(
            feature_path,
            embedding
        )

        num_processed += 1

    except Exception as e:

        failed.append({
            "group": group,
            "image": relative_path,
            "reason": str(e)
        })


# ============================================================
# SAVE FAILED IMAGES
# ============================================================

if failed:

    os.makedirs(
        FEATURE_ROOT,
        exist_ok=True
    )

    failed_df = pd.DataFrame(failed)

    failed_df.to_csv(
        FAILED_FILE,
        index=False
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 60)

print(
    f"Processed:        {num_processed}"
)

print(
    f"Already existed:  {num_skipped}"
)

print(
    f"Failed:           {len(failed)}"
)

print(
    f"Features saved:   {FEATURE_ROOT}"
)

if failed:
    print(
        f"Failed list:      {FAILED_FILE}"
    )

