"""Roboflow inference wrapper (REQ-4)."""

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

from utils.parser import BoundingBox


class GolfBallInference:
    """Wrapper for Roboflow inference API for golf ball detection."""

    MODEL_ID = "golf-ball-tracker-sksye/7"
    API_URL = "https://detect.roboflow.com"

    def __init__(self, api_key: str | None = None):
        """
        Initialize the inference client.

        Args:
            api_key: Roboflow API key. If not provided, will load from environment.
        """
        load_dotenv()

        self.api_key = api_key or os.getenv("ROBOFLOW_API_KEY")
        if not self.api_key:
            raise ValueError("ROBOFLOW_API_KEY not found in environment variables")

        self.client = InferenceHTTPClient(
            api_url=self.API_URL,
            api_key=self.api_key
        )

    def predict(
        self,
        image: np.ndarray | str | Path,
        confidence_threshold: float = 0.5
    ) -> dict[str, Any]:
        """
        Run inference on an image.

        Args:
            image: Image as numpy array (BGR) or path to image file
            confidence_threshold: Minimum confidence for detections

        Returns:
            Dictionary containing:
                - predictions: List of detection dictionaries
                - bboxes: List of BoundingBox objects
                - image_size: (width, height) tuple
        """
        # Handle image input
        if isinstance(image, (str, Path)):
            image_path = str(image)
            img = cv2.imread(image_path)
            if img is None:
                raise FileNotFoundError(f"Could not load image: {image_path}")
        else:
            img = image
            # Save to temp file for API
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                cv2.imwrite(f.name, img)
                image_path = f.name

        h, w = img.shape[:2]

        # Run inference
        result = self.client.infer(image_path, model_id=self.MODEL_ID)

        # Parse predictions
        predictions = result.get("predictions", [])
        bboxes = []

        for pred in predictions:
            if pred.get("confidence", 0) >= confidence_threshold:
                # Roboflow returns center coordinates and dimensions
                x_center = pred["x"]
                y_center = pred["y"]
                width = pred["width"]
                height = pred["height"]

                x1 = int(x_center - width / 2)
                y1 = int(y_center - height / 2)
                x2 = int(x_center + width / 2)
                y2 = int(y_center + height / 2)

                bboxes.append(BoundingBox(
                    x1=max(0, x1),
                    y1=max(0, y1),
                    x2=min(w, x2),
                    y2=min(h, y2),
                    class_id=0
                ))

        return {
            "predictions": predictions,
            "bboxes": bboxes,
            "image_size": (w, h),
            "raw_response": result
        }

    def compare_confidence(
        self,
        original: np.ndarray,
        augmented: np.ndarray
    ) -> dict[str, Any]:
        """
        Compare detection confidence between original and augmented images.

        This is useful for testing model robustness to augmentations.

        Args:
            original: Original image (BGR format)
            augmented: Augmented image (BGR format)

        Returns:
            Dictionary containing:
                - original_results: Predictions for original image
                - augmented_results: Predictions for augmented image
                - confidence_delta: Difference in average confidence
                - detection_delta: Difference in number of detections
        """
        original_results = self.predict(original, confidence_threshold=0.0)
        augmented_results = self.predict(augmented, confidence_threshold=0.0)

        # Calculate average confidence
        orig_preds = original_results["predictions"]
        aug_preds = augmented_results["predictions"]

        orig_avg_conf = (
            sum(p["confidence"] for p in orig_preds) / len(orig_preds)
            if orig_preds else 0.0
        )
        aug_avg_conf = (
            sum(p["confidence"] for p in aug_preds) / len(aug_preds)
            if aug_preds else 0.0
        )

        return {
            "original_results": original_results,
            "augmented_results": augmented_results,
            "original_avg_confidence": orig_avg_conf,
            "augmented_avg_confidence": aug_avg_conf,
            "confidence_delta": aug_avg_conf - orig_avg_conf,
            "detection_delta": len(aug_preds) - len(orig_preds),
        }

    def batch_predict(
        self,
        images: list[np.ndarray | str | Path],
        confidence_threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        """
        Run inference on multiple images.

        Args:
            images: List of images (numpy arrays or paths)
            confidence_threshold: Minimum confidence for detections

        Returns:
            List of prediction dictionaries
        """
        return [
            self.predict(img, confidence_threshold)
            for img in images
        ]
