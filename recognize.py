"""
Module 8: Real-Time Multi-Person Face Recognition Engine (`recognize.py`)
===========================================================================
Orchestrates the live video recognition loop:
Camera Stream -> YOLO Multi-Face Detection -> ArcFace 512-D Embedding Extraction ->
In-Memory SQLite/Disk Vector Search -> Cosine Distance Nearest-Neighbor Matching ->
Terminal Event Logging ("Welcome <Name>") -> Real-Time GUI Overlay.
"""

import os
import sys
import time
from typing import List, Tuple, Dict, Optional
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.camera import CameraManager
from core.detector import YOLOFaceDetector, FaceDetection
from core.embedding import ArcFaceEmbeddingExtractor
from database.db_handler import DatabaseHandler, MatchResult


class RealtimeRecognitionEngine:
    """
    Production-grade Real-Time Multi-Person Facial Recognition Engine.
    Encapsulates in-memory embedding caching, camera frame ingestion,
    multi-face YOLO detection, ArcFace feature extraction, vector distance search,
    and visual window rendering.
    """

    def __init__(
        self,
        db_path: str = "database/faces.db",
        distance_threshold: float = 0.40,
        welcome_cooldown_seconds: float = 3.0,
        auto_close_on_verify: bool = True
    ) -> None:
        """
        Initialize the Recognition Engine components and warm up neural models.

        :param db_path: Path to SQLite database file.
        :param distance_threshold: Maximum Cosine Distance threshold for matching (default 0.40).
        :param welcome_cooldown_seconds: Anti-spam time interval between greeting logs per person.
        :param auto_close_on_verify: Automatically release camera and close window once a known identity is verified.
        """
        self.db_path: str = db_path
        self.distance_threshold: float = distance_threshold
        self.welcome_cooldown_seconds: float = welcome_cooldown_seconds
        self.auto_close_on_verify: bool = auto_close_on_verify

        # Initialize core sub-modules
        self.detector: YOLOFaceDetector = YOLOFaceDetector(conf_threshold=0.35, device="cpu")
        self.extractor: ArcFaceEmbeddingExtractor = ArcFaceEmbeddingExtractor()
        self.db_handler: DatabaseHandler = DatabaseHandler(db_path=self.db_path)

        # In-memory vector cache to avoid redundant SQLite read queries during 30 FPS video loops
        # Cache Structure: List of tuples (user_id, user_name, embedding_vector_ndarray)
        self.vector_cache: List[Tuple[int, str, np.ndarray]] = []
        
        # Tracking last greeted timestamp per user name to prevent terminal log spamming
        self.last_greeted_times: Dict[str, float] = {}

        self.reload_vector_cache()

    def reload_vector_cache(self) -> None:
        """
        Reload all registered embeddings from SQLite DB into high-speed RAM vector cache.
        """
        self.vector_cache = self.db_handler.fetch_all_embeddings()
        logger_msg = f"Loaded {len(self.vector_cache)} vector embeddings into in-memory recognition cache."
        print(f"[RECOGNITION ENGINE] {logger_msg}")

    def find_best_match(self, target_embedding: np.ndarray) -> Tuple[str, float, float]:
        """
        Find nearest-neighbor identity match for a target embedding against RAM vector cache.

        :param target_embedding: L2 normalized 512-D float32 array.
        :return: Tuple of (Matched_Name_Or_Unknown, Cosine_Distance, Confidence_Percentage).
        """
        if not self.vector_cache:
            return "Unknown", 1.0, 0.0

        min_dist = float("inf")
        best_name = "Unknown"

        target_vec = target_embedding.astype(np.float32)

        # Compute Cosine Distance against cached vector embeddings: Distance = 1.0 - (T . DB_vec)
        for user_id, name, db_vec in self.vector_cache:
            similarity = float(np.dot(target_vec, db_vec))
            distance = 1.0 - similarity

            if distance < min_dist:
                min_dist = distance
                best_name = name

        if min_dist <= self.distance_threshold:
            confidence = max(0.0, min(100.0, (1.0 - min_dist) * 100.0))
            return best_name, min_dist, confidence

        return "Unknown", min_dist, 0.0

    def trigger_terminal_greeting(self, name: str) -> None:
        """
        Print "Welcome <Name>" greeting in terminal with anti-spam cooldown protection.

        :param name: Person name.
        """
        if name == "Unknown":
            return

        now = time.time()
        last_time = self.last_greeted_times.get(name, 0.0)

        if (now - last_time) >= self.welcome_cooldown_seconds:
            print(f"\n🎉 Welcome {name}! Identity Verified.")
            self.last_greeted_times[name] = now

    def run_recognition_loop(self) -> None:
        """
        Execute the live real-time multi-person video recognition loop.
        """
        print("=" * 75)
        print("      FACIAL RECOGNITION SYSTEM — REAL-TIME IDENTIFICATION ENGINE")
        print("      Press 'q' or 'ESC' on the video preview window to stop.")
        print("=" * 75)

        with CameraManager(camera_id=0, width=1280, height=720, fps=30) as cam:
            if not cam.is_opened():
                print("❌ ERROR: Failed to open video capture device. Engine stopped.")
                return

            print("\n✅ Camera Active! Live recognition loop running...")
            frame_count = 0

            while True:
                success, frame = cam.read_frame(flush_buffer=True)
                if not success or frame is None:
                    continue

                frame_count += 1

                # 1. Multi-Face Detection via YOLO (Module 3)
                detections: List[FaceDetection] = self.detector.detect_faces(frame)

                # 2. Process each detected face independently
                for det in detections:
                    # Extract 512-D ArcFace embedding (Module 4)
                    target_embedding = self.extractor.get_embedding(det.face_chip)

                    # Vector Search against cached database vectors
                    name, distance, confidence = self.find_best_match(target_embedding)

                    # Trigger Terminal Greeting ("Welcome <Name>")
                    if name != "Unknown":
                        self.trigger_terminal_greeting(name)
                        if self.auto_close_on_verify:
                            # Freeze overlay on window for 2 seconds then exit loop
                            box_color = (0, 255, 0)
                            x1, y1, x2, y2 = det.bbox
                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                            label = f"{name} ({confidence:.1f}%)"
                            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            cv2.imshow("Real-Time Multi-Person Face Recognition (Module 8)", frame)
                            cv2.waitKey(2000)
                            print(f"\n✅ Identity verified for '{name}'. Automatically closing camera stream...")
                            cv2.destroyAllWindows()
                            return

                    # Determine Bounding Box Color: Green for Known Identity, Red for Unknown
                    box_color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    x1, y1, x2, y2 = det.bbox

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                    # Construct Label Badge
                    if name != "Unknown":
                        label = f"{name} ({confidence:.1f}%)"
                    else:
                        label = f"Unknown ({distance:.2f})"

                    # Render Text Label Badge with dark background for contrast
                    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                    cv2.rectangle(
                        frame,
                        (x1, y1 - text_h - baseline - 8),
                        (x1 + text_w + 6, y1),
                        box_color,
                        -1
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x1 + 3, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0) if name != "Unknown" else (255, 255, 255),
                        1,
                        cv2.LINE_AA
                    )

                # Render Live GUI Window
                status_text = f"FPS/Frame: #{frame_count} | Registered Users: {len(self.vector_cache)} | Active Faces: {len(detections)}"
                cv2.putText(frame, status_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                try:
                    cv2.imshow("Real-Time Multi-Person Face Recognition (Module 8)", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        print("\nUser requested shutdown. Stopping recognition engine...")
                        break
                except cv2.error:
                    pass

            cv2.destroyAllWindows()
            print(f"Recognition loop terminated cleanly after {frame_count} frames.")


if __name__ == "__main__":
    engine = RealtimeRecognitionEngine()
    engine.run_recognition_loop()
