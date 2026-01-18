"""YOLOv8 person detector wrapper."""

import numpy as np
import torch
from ultralytics import YOLO
from typing import List, Tuple, Optional
import os


class PersonDetector:
    """YOLOv8-based person detector."""

    # COCO dataset class ID for person
    PERSON_CLASS_ID = 0

    def __init__(self, config):
        """
        Initialize YOLOv8 detector.

        Args:
            config: Configuration object with detection settings
        """
        self.config = config
        self.model_name = config.get('detection.model', 'yolov8s')
        self.confidence_threshold = config.get('detection.confidence_threshold', 0.5)
        self.iou_threshold = config.get('detection.iou_threshold', 0.4)
        self.person_class_only = config.get('detection.person_class_only', True)

        # Set device
        device = config.get('detection.device', 'auto')
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        # Load model
        self.model = self._load_model()

        print(f"[Detector] Initialized {self.model_name} on {self.device}")
        print(f"[Detector] Confidence threshold: {self.confidence_threshold}")

    def _load_model(self) -> YOLO:
        """
        Load YOLOv8 model.

        Returns:
            Loaded YOLO model
        """
        try:
            # Try to load pretrained model (will download if not exists)
            model = YOLO(f'{self.model_name}.pt')

            # Move model to device
            model.to(self.device)

            return model

        except Exception as e:
            print(f"[Detector] Error loading model: {e}")
            print(f"[Detector] Falling back to yolov8n (nano) model")

            # Fallback to smallest model
            model = YOLO('yolov8n.pt')
            model.to(self.device)
            return model

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect people in frame.

        Args:
            frame: Input frame as numpy array (BGR format)

        Returns:
            List of detections as (x1, y1, x2, y2, confidence)
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
            device=self.device
        )

        detections = []

        # Extract detections
        for result in results:
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                # Get class ID
                class_id = int(box.cls[0])

                # Filter for person class if enabled
                if self.person_class_only and class_id != self.PERSON_CLASS_ID:
                    continue

                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                # Get confidence
                confidence = float(box.conf[0])

                # Convert to integers
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                detections.append((x1, y1, x2, y2, confidence))

        return detections

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Tuple[int, int, int, int, float]]]:
        """
        Detect people in multiple frames (batch processing).

        Args:
            frames: List of input frames

        Returns:
            List of detection lists, one per frame
        """
        # Run batch inference
        results = self.model(
            frames,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
            device=self.device
        )

        batch_detections = []

        for result in results:
            detections = []
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    # Get class ID
                    class_id = int(box.cls[0])

                    # Filter for person class if enabled
                    if self.person_class_only and class_id != self.PERSON_CLASS_ID:
                        continue

                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                    # Get confidence
                    confidence = float(box.conf[0])

                    # Convert to integers
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    detections.append((x1, y1, x2, y2, confidence))

            batch_detections.append(detections)

        return batch_detections

    def warmup(self, frame_shape: Tuple[int, int, int] = (640, 640, 3)):
        """
        Warm up the model with a dummy inference.

        Args:
            frame_shape: Shape of frame to use for warmup (height, width, channels)
        """
        print("[Detector] Warming up model...")
        dummy_frame = np.zeros(frame_shape, dtype=np.uint8)
        self.detect(dummy_frame)
        print("[Detector] Warmup complete")

    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'person_class_only': self.person_class_only
        }

    def __repr__(self) -> str:
        """String representation of detector."""
        return f"PersonDetector(model={self.model_name}, device={self.device})"
