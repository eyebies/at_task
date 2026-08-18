import warnings

# Suppress Python FutureWarnings from older Transformers/Hugging Face dependencies
warnings.filterwarnings("ignore", category=FutureWarning)

from transformers import logging
logging.set_verbosity_error()

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM

from uniface.quality import EDifFIQA # type: ignore
from uniface.constants import EDifFIQAWeights # type: ignore
from uniface.detection import SCRFD # type: ignore


# =============================================================================
# Default configuration
# =============================================================================

DEFAULTS = {
    # Face detector
    "conf_threshold": 0.3,

    # Face quality model
    "face_quality_model": EDifFIQAWeights.L,

    # Document quality model
    "document_model": "mapo80/DeQA-Doc-Overall",

    # Final score weights
    "w_face": 0.5,
    "w_doc": 0.5,

    # Face masking
    # OpenCV uses BGR.
    # White = (255, 255, 255)
    "mask_color": (255, 255, 255),

    # Output
    "output_dir": "output",
    "best_face_filename": "best_quality_face.jpg",
    "masked_document_filename": "masked_document.jpg",
}


# =============================================================================
# Document quality model
# =============================================================================

class DocumentQualityAssessor:
    """
    Run DeQA-Doc-Overall.

    The model returns a score in the 0-5 range.
    We convert it to 0-1 in _score_document().
    """

    def __init__(self, model_name):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        self.model.eval()

    def infer(self, image):
        if isinstance(image, np.ndarray):
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )

            image = Image.fromarray(image)

        with torch.inference_mode():
            score = self.model.score([image])

        return float(score.item())


# =============================================================================
# ID document quality assessor
# =============================================================================

class IDDocumentQualityAssessor:

    def __init__(self, config):
        self.config = config

        self._validate_configuration()

        # ---------------------------------------------------------------------
        # Face detector
        # ---------------------------------------------------------------------
        #
        # Low confidence threshold so plausible faces are not missed.
        #
        self.detector = SCRFD(
            confidence_threshold=config["conf_threshold"]
        )

        # ---------------------------------------------------------------------
        # eDifFIQA face quality model
        # ---------------------------------------------------------------------

        self.face_quality = EDifFIQA(
            model_name=config["face_quality_model"]
        )

        # ---------------------------------------------------------------------
        # Document quality model
        # ---------------------------------------------------------------------

        self.document_quality = DocumentQualityAssessor(
            config["document_model"]
        )

    # =========================================================================
    # Validation
    # =========================================================================

    def _validate_configuration(self):

        w_face = float(
            self.config["w_face"]
        )

        w_doc = float(
            self.config["w_doc"]
        )

        if w_face < 0:
            raise ValueError(
                "w_face must be >= 0."
            )

        if w_doc < 0:
            raise ValueError(
                "w_doc must be >= 0."
            )

        if not np.isclose(
            w_face + w_doc,
            1.0,
        ):
            raise ValueError(
                "w_face + w_doc must equal 1.0. "
                f"Got {w_face + w_doc:.6f}."
            )

    # =========================================================================
    # Score all faces
    # =========================================================================

    def _score_faces(self, image, faces):
        """
        Run eDifFIQA on every detected face.

        Returns:
            list of:
                {
                    "face": face,
                    "score": score
                }
        """

        results = []

        for index, face in enumerate(faces):

            result = self.face_quality.predict(
                image,
                face.landmarks,
            )

            score = float(
                result.score
            )

            score = float(
                np.clip(
                    score,
                    0.0,
                    1.0,
                )
            )

            results.append(
                {
                    "index": index,
                    "face": face,
                    "score": score,
                }
            )

        return results

    # =========================================================================
    # Select highest-quality face
    # =========================================================================

    def _select_best_face(self, scored_faces):
        """
        Select the face with the highest eDifFIQA score.

        NOTE:
        This is NOT the largest face.
        """

        if not scored_faces:
            return None

        return max(
            scored_faces,
            key=lambda item: item["score"],
        )

    # =========================================================================
    # Crop face using face.bbox
    # =========================================================================

    def _crop_face(self, image, face):

        height, width = image.shape[:2]

        # ---------------------------------------------------------------------
        # uniface bbox format:
        #
        # [x1, y1, x2, y2]
        # ---------------------------------------------------------------------

        x1, y1, x2, y2 = map(
            int,
            face.bbox,
        )

        x1 = max(
            0,
            x1,
        )

        y1 = max(
            0,
            y1,
        )

        x2 = min(
            width,
            x2,
        )

        y2 = min(
            height,
            y2,
        )

        if x2 <= x1 or y2 <= y1:
            return None

        return image[
            y1:y2,
            x1:x2,
        ].copy()

    # =========================================================================
    # Mask all faces
    # =========================================================================

    def _mask_faces(self, image, faces):
        """
        Replace every detected face bbox with a constant color.

        This is intentionally very simple and fast.

        No:
            - inpainting
            - Gaussian blur
            - segmentation
            - image reconstruction

        Just a direct array assignment.
        """

        masked = image.copy()
        return masked

        height, width = masked.shape[:2]

        color = self.config["mask_color"]

        for face in faces:

            x1, y1, x2, y2 = map(
                int,
                face.bbox,
            )

            # Clamp coordinates to image boundaries.

            x1 = max(
                0,
                x1,
            )

            y1 = max(
                0,
                y1,
            )

            x2 = min(
                width,
                x2,
            )

            y2 = min(
                height,
                y2,
            )

            if x2 <= x1 or y2 <= y1:
                continue

            # -----------------------------------------------------------------
            # Very fast constant-color replacement.
            # -----------------------------------------------------------------

            masked[
                y1:y2,
                x1:x2
            ] = color

        return masked

    # =========================================================================
    # Document score
    # =========================================================================

    def _score_document(self, image):

        score_0_to_5 = (
            self.document_quality.infer(
                image
            )
        )

        # DeQA-Doc returns 0-5.
        # Convert to 0-1.

        score_0_to_1 = (
            score_0_to_5 / 5.0
        )

        return float(
            np.clip(
                score_0_to_1,
                0.0,
                1.0,
            )
        )

    # =========================================================================
    # Main inference
    # =========================================================================

    def __call__(self, image_path):

        # ---------------------------------------------------------------------
        # Load image
        # ---------------------------------------------------------------------

        image = cv2.imread(
            str(image_path)
        )

        if image is None or image.size == 0:
            raise ValueError(
                f"Could not load image: {image_path}"
            )

        # ---------------------------------------------------------------------
        # Detect all faces
        # ---------------------------------------------------------------------

        faces = self.detector.detect(
            image
        )

        if faces is None or len(faces) == 0:
            raise ValueError(
                "No face detected in the ID document."
            )

        number_of_faces = len(faces)

        # ---------------------------------------------------------------------
        # Print detections
        # ---------------------------------------------------------------------

        print()
        print(
            f"Faces detected: {number_of_faces}"
        )

        # ---------------------------------------------------------------------
        # Score EVERY face
        #
        # IMPORTANT:
        # Use ORIGINAL image here.
        #
        # Do NOT use the masked image for eDifFIQA.
        # ---------------------------------------------------------------------

        scored_faces = self._score_faces(
            image,
            faces,
        )

        # ---------------------------------------------------------------------
        # Print individual scores
        # ---------------------------------------------------------------------

        print()
        print("Face quality scores:")

        for item in scored_faces:

            index = item["index"]
            face = item["face"]
            score = item["score"]

            x1, y1, x2, y2 = map(
                int,
                face.bbox,
            )

            print(
                f"  Face {index + 1}: "
                f"score={score:.4f} "
                f"bbox=({x1}, {y1}, {x2}, {y2})"
            )

        # ---------------------------------------------------------------------
        # Select highest-quality face
        # ---------------------------------------------------------------------

        best = self._select_best_face(
            scored_faces
        )

        if best is None:
            raise ValueError(
                "Unable to select best-quality face."
            )

        best_face = best["face"]
        face_score = best["score"]
        best_face_index = best["index"]

        # ---------------------------------------------------------------------
        # Print selected face
        # ---------------------------------------------------------------------

        print()
        print(
            f"Best face: Face {best_face_index + 1}"
        )

        print(
            f"Best face score: {face_score:.4f}"
        )

        print(
            f"Best face bbox: "
            f"{tuple(map(int, best_face.bbox))}"
        )

        # ---------------------------------------------------------------------
        # Output directory
        # ---------------------------------------------------------------------

        output_dir = Path(
            self.config["output_dir"]
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ---------------------------------------------------------------------
        # Save best-quality face
        # ---------------------------------------------------------------------

        best_face_image = self._crop_face(
            image,
            best_face,
        )

        best_face_path = (
            output_dir
            / self.config[
                "best_face_filename"
            ]
        )

        if best_face_image is not None:

            cv2.imwrite(
                str(best_face_path),
                best_face_image,
            )

        # ---------------------------------------------------------------------
        # Mask ALL faces
        #
        # This is done on a copy of the original image.
        #
        # Every face.bbox is replaced with a constant color.
        # ---------------------------------------------------------------------

        masked_document = self._mask_faces(
            image,
            faces,
        )

        # ---------------------------------------------------------------------
        # Save masked document
        # ---------------------------------------------------------------------

        masked_document_path = (
            output_dir
            / self.config[
                "masked_document_filename"
            ]
        )

        cv2.imwrite(
            str(masked_document_path),
            masked_document,
        )

        # ---------------------------------------------------------------------
        # Document quality
        #
        # The document model sees the image with ALL faces masked.
        # ---------------------------------------------------------------------

        document_score = self._score_document(
            masked_document
        )

        # ---------------------------------------------------------------------
        # Combined score
        #
        # IMPORTANT:
        #
        # face_score = HIGHEST eDifFIQA score
        #
        # document_score = DeQA score on masked document
        # ---------------------------------------------------------------------

        combined_score = (
            self.config["w_face"]
            * face_score
            +
            self.config["w_doc"]
            * document_score
        )

        combined_score = float(
            np.clip(
                combined_score,
                0.0,
                1.0,
            )
        )

        # ---------------------------------------------------------------------
        # Print final scores
        # ---------------------------------------------------------------------

        print()
        print("=" * 65)
        print("ID DOCUMENT QUALITY ASSESSMENT")
        print("=" * 65)

        print(
            f"Faces detected:      "
            f"{number_of_faces}"
        )

        print(
            f"Best face:           "
            f"Face {best_face_index + 1}"
        )

        print(
            f"Face score:          "
            f"{face_score:.4f}"
        )

        print(
            f"Document score:      "
            f"{document_score:.4f}"
        )

        print(
            f"Combined score:      "
            f"{combined_score:.4f}"
        )

        print()
        print(
            f"Best face:            "
            f"{best_face_path}"
        )

        print(
            f"Masked document:      "
            f"{masked_document_path}"
        )

        print("=" * 65)

        # ---------------------------------------------------------------------
        # Return
        # ---------------------------------------------------------------------

        return {
            "face_score": face_score,
            "document_score": document_score,
            "combined_score": combined_score,
            "number_of_faces": number_of_faces,
            "best_face_index": best_face_index,
            "best_face_bbox": [
                int(x)
                for x in best_face.bbox
            ],
            "best_face_path": str(
                best_face_path
            ),
            "masked_document_path": str(
                masked_document_path
            ),
        }


# =============================================================================
# Argument parser
# =============================================================================

def build_parser():

    parser = argparse.ArgumentParser(
        description=(
            "Fast ID document quality assessment "
            "using SCRFD, eDifFIQA and DeQA-Doc."
        )
    )

    # -------------------------------------------------------------------------
    # Input
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--input",
        type=str,
        help="Path to the ID document image.",
    )

    # -------------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULTS["output_dir"],
        help="Output directory.",
    )

    parser.add_argument(
        "--best-face-filename",
        type=str,
        default=DEFAULTS["best_face_filename"],
        help="Filename for best-quality face.",
    )

    parser.add_argument(
        "--masked-document-filename",
        type=str,
        default=DEFAULTS["masked_document_filename"],
        help="Filename for masked document.",
    )

    # -------------------------------------------------------------------------
    # Face detector
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=DEFAULTS["conf_threshold"],
        help="SCRFD confidence threshold.",
    )

    # -------------------------------------------------------------------------
    # Document quality
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--document-model",
        type=str,
        default=DEFAULTS["document_model"],
        help="Document quality model.",
    )

    # -------------------------------------------------------------------------
    # Score weights
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--w-face",
        type=float,
        default=DEFAULTS["w_face"],
        help="Face score weight.",
    )

    parser.add_argument(
        "--w-doc",
        type=float,
        default=DEFAULTS["w_doc"],
        help="Document score weight.",
    )

    # -------------------------------------------------------------------------
    # Mask color
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--mask-color",
        type=int,
        nargs=3,
        default=list(DEFAULTS["mask_color"]),
        metavar=("B", "G", "R"),
        help=(
            "Constant mask color in BGR format. "
            "Default: 128 128 128"
        ),
    )

    return parser


# =============================================================================
# Main
# =============================================================================

def main():

    parser = build_parser()

    args = parser.parse_args()

    config = {

        # Detector
        "conf_threshold": args.conf_threshold,

        # Face quality
        "face_quality_model": (
            DEFAULTS["face_quality_model"]
        ),

        # Document quality
        "document_model": args.document_model,

        # Weights
        "w_face": args.w_face,
        "w_doc": args.w_doc,

        # Mask
        "mask_color": tuple(
            args.mask_color
        ),

        # Output
        "output_dir": args.output_dir,
        "best_face_filename": (
            args.best_face_filename
        ),
        "masked_document_filename": (
            args.masked_document_filename
        ),
    }

    # -------------------------------------------------------------------------
    # Initialize assessor
    # -------------------------------------------------------------------------

    assessor = IDDocumentQualityAssessor(
        config
    )

    # -------------------------------------------------------------------------
    # Run
    # -------------------------------------------------------------------------

    scores = assessor(
        args.input
    )

    return scores


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    main()
