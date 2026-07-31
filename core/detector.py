"""
Module 3: Face Detection Subsystem
===================================
Production-quality YOLO Face detector wrapper providing face localization,
bounding box regression, confidence filtering, safe spatial cropping, and visualization.
"""

import os
import sys
import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional
import cv2
import numpy as np
from ultralytics import YOLO

# Configure module-level logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class FaceDetection:
    """
    Structured data container representing a single detected face instance.
    """
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) absolute pixel coordinates
    confidence: float                 # Detection confidence score [0.0, 1.0]
    face_chip: np.ndarray             # Cropped BGR image slice corresponding to the face


class YOLOFaceDetector:
    """
    Production-grade YOLO Face Detector wrapper.
    Encapsulates model initialization, GPU/CPU inference execution,
    bounding box boundary clipping, and face chip cropping.
    """

    def __init__(
        self,
        model_path: str = "yolov8n-face.pt",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cpu"
    ) -> None:
        """
        Initialize the YOLO Face detector model and parameters.

        :param model_path: Path to YOLO weights file (.pt or .onnx).
        :param conf_threshold: Minimum confidence score threshold [0.0, 1.0].
        :param iou_threshold: Non-Maximum Suppression (NMS) IoU threshold.
        :param device: Inference device ('cpu', 'cuda', 'cuda:0').
        """
        self.model_path: str = model_path
        self.conf_threshold: float = conf_threshold
        self.iou_threshold: float = iou_threshold
        self.device: str = device

        logger.info(f"Loading YOLO Face model from '{self.model_path}' on device '{self.device}'...")
        
        # Fallback download check: if local custom path missing, use ultralytics standard yolo11n / yolov8n
        try:
            if not os.path.exists(self.model_path) and not self.model_path.endswith("-face.pt"):
                logger.warning(f"Weights file '{self.model_path}' not found locally. Falling back to 'yolov8n-face.pt'.")
                self.model_path = "yolov8n-face.pt"
            
            self.model = YOLO(self.model_path)
            logger.info("YOLO Face Model successfully loaded and ready for inference.")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            # Fallback to standard lightweight YOLO model if face-specific model fails download
            logger.info("Attempting fallback to standard lightweight 'yolov8n.pt'...")
            self.model = YOLO("yolov8n.pt")

    def detect_faces(self, frame: np.ndarray) -> List[FaceDetection]:
        """
        Execute face detection on a single video frame or image array.

        :param frame: Input image in BGR format with shape (Height, Width, 3) and dtype uint8.
        :return: List of FaceDetection objects containing bounding boxes, confidences, and cropped chips.
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame provided to detect_faces. Returning empty list.")
            return []

        h, w, c = frame.shape

        # Execute YOLO neural network inference
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        detections: List[FaceDetection] = []

        if not results or len(results) == 0:
            return detections

        first_result = results[0]
        boxes = first_result.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        # Extract bounding box coordinates tensor and confidence scores
        xyxy_tensor = boxes.xyxy.cpu().numpy()  # Shape: (N, 4)
        conf_tensor = boxes.conf.cpu().numpy()  # Shape: (N,)

        for idx in range(len(xyxy_tensor)):
            raw_x1, raw_y1, raw_x2, raw_y2 = xyxy_tensor[idx]
            score = float(conf_tensor[idx])

            # Apply safe spatial boundary clipping against frame boundaries [0, w] and [0, h]
            x1 = max(0, min(int(raw_x1), w - 1))
            y1 = max(0, min(int(raw_y1), h - 1))
            x2 = max(x1 + 1, min(int(raw_x2), w))
            y2 = max(y1 + 1, min(int(raw_y2), h))

            # Crop face region slice from original frame
            face_chip = frame[y1:y2, x1:x2].copy()

            if face_chip.size == 0 or face_chip.shape[0] == 0 or face_chip.shape[1] == 0:
                logger.warning(f"Invalid cropped face chip dimension for box [{x1}, {y1}, {x2}, {y2}]. Skipping.")
                continue

            detection = FaceDetection(
                bbox=(x1, y1, x2, y2),
                confidence=score,
                face_chip=face_chip
            )
            detections.append(detection)

        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[FaceDetection],
        box_color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw bounding box rectangles and confidence text overlays onto a frame copy.

        :param frame: Original image frame (BGR uint8).
        :param detections: List of FaceDetection objects to overlay.
        :param box_color: Color tuple (B, G, R). Default is bright green (0, 255, 0).
        :param thickness: Line thickness in pixels.
        :return: Annotated image frame copy.
        """
        annotated_frame = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            score = det.confidence

            # Draw bounding box rectangle
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, thickness)

            # Draw text label overlay
            label = f"Face: {score * 100:.1f}%"
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Draw background text box for legibility
            cv2.rectangle(
                annotated_frame,
                (x1, y1 - text_h - baseline - 5),
                (x1 + text_w, y1),
                box_color,
                -1
            )
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA
            )

        return annotated_frame


if __name__ == "__main__":
    print("=" * 60)
    print(" MODULE 3: YOLO FACE DETECTOR TEST & VERIFICATION")
    print("=" * 60)

    # 1. Instantiate YOLO Face Detector
    detector = YOLOFaceDetector(conf_threshold=0.4, device="cpu")

    # 2. Test with camera feed if available, or synthetic frame
    from core.camera import CameraManager
    
    print("\nAttempting camera capture test for face detection...")
    with CameraManager(camera_id=0, width=1280, height=720) as cam:
        if cam.is_opened():
            print("Reading camera frame for detection...")
            success, frame = cam.read_frame(flush_buffer=True)
            if success and frame is not None:
                print(f"Frame ingested successfully. Shape={frame.shape}")
                
                # Execute face detection
                detections = detector.detect_faces(frame)
                print(f"\nTotal Faces Detected: {len(detections)}")
                
                for idx, det in enumerate(detections, 1):
                    x1, y1, x2, y2 = det.bbox
                    print(f"  Face #{idx}: Box=[{x1}, {y1}, {x2}, {y2}], Conf={det.confidence*100:.2f}%, Crop Shape={det.face_chip.shape}")

                # Draw bounding boxes and render window preview
                annotated = detector.draw_detections(frame, detections)
                try:
                    cv2.imshow("YOLO Face Detection Test (Module 3)", annotated)
                    print("\nRendering detection preview window. Press any key to close...")
                    cv2.waitKey(2000)
                    cv2.destroyAllWindows()
                except cv2.error:
                    logger.warning("Headless environment detected. Skipping cv2.imshow preview.")
            else:
                print("Failed to acquire frame from camera.")
        else:
            print("No active camera found. Creating synthetic face image test...")
            # Create synthetic test image matrix
            test_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.circle(test_img, (320, 240), 80, (200, 200, 200), -1) # Mock head
            cv2.circle(test_img, (290, 220), 12, (50, 50, 50), -1)   # Mock eye
            cv2.circle(test_img, (350, 220), 12, (50, 50, 50), -1)   # Mock eye
            
            detections = detector.detect_faces(test_img)
            print(f"Synthetic Frame Test Completed. Detections count: {len(detections)}")

    print("=" * 60)
