"""
Module 7: User Registration & Identity Enrollment Entrypoint (`register.py`)
=============================================================================
Orchestrates the complete facial identity registration pipeline:
Camera Ingestion -> YOLO Face Detection -> ArcFace 512-D Embedding Extraction ->
User Name Input -> Dual Persistence (.npy Disk Storage + SQLite Database BLOB).
"""

import os
import sys
import time
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.camera import CameraManager
from core.detector import YOLOFaceDetector
from core.embedding import ArcFaceEmbeddingExtractor
from core.storage import DiskEmbeddingStorage
from database.db_handler import DatabaseHandler


def register_user_pipeline(hold_seconds: int = 5) -> bool:
    """
    Execute the interactive user registration and biometric enrollment pipeline.

    Workflow Sequence:
    1. Initialize Camera, YOLO Face Detector, ArcFace Extractor, SQLite DB, and Disk Storage.
    2. Open live video stream and detect face bounding box.
    3. Once face is detected, extract 512-D ArcFace embedding and display a 5-second countdown.
    4. Automatically release camera hardware and close GUI window.
    5. Prompt user in terminal for their identity name.
    6. Save embedding vector as binary .npy file in database/embeddings/<name>/vector_XX.npy.
    7. Insert user metadata and binary BLOB vector into SQLite database (database/faces.db).
    8. Print registration success report.

    :param hold_seconds: Duration in seconds to hold preview window after face capture.
    :return: True if registration succeeded, False otherwise.
    """
    print("=" * 75)
    print("      FACIAL RECOGNITION SYSTEM — USER REGISTRATION & ENROLLMENT")
    print("=" * 75)

    # 1. Initialize Subsystem Components
    detector = YOLOFaceDetector(conf_threshold=0.35, device="cpu")
    extractor = ArcFaceEmbeddingExtractor()
    db_handler = DatabaseHandler(db_path="database/faces.db")
    disk_storage = DiskEmbeddingStorage(base_dir="database/embeddings")

    captured_embedding: float = None
    captured_chip: float = None
    face_detected_time: float = None

    print("\n[STEP 1] Launching Camera. Please position your face in front of the lens...")

    # 2. Ingest Video Stream & Detect Face
    with CameraManager(camera_id=0, width=1280, height=720, fps=30) as cam:
        if not cam.is_opened():
            print("❌ ERROR: Failed to open video capture device. Registration aborted.")
            return False

        print("✅ Camera Active. Looking for a face...")

        while True:
            success, frame = cam.read_frame(flush_buffer=True)
            if not success or frame is None:
                continue

            # Execute YOLO Face Detection (Module 3)
            detections = detector.detect_faces(frame)

            if len(detections) > 0:
                first_face = detections[0]

                if face_detected_time is None:
                    face_detected_time = time.time()
                    captured_chip = first_face.face_chip
                    # Extract 512-D ArcFace Embedding Vector (Module 4)
                    captured_embedding = extractor.get_embedding(captured_chip)

                elapsed = time.time() - face_detected_time
                remaining = max(0, int(hold_seconds - elapsed))

                # Draw green bounding box and countdown badge
                x1, y1, x2, y2 = first_face.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                badge_text = f"FACE CAPTURED! Closing in {remaining}s..."
                cv2.putText(frame, badge_text, (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # Render preview window
                try:
                    cv2.imshow("Enrollment Preview (Module 7)", frame)
                    cv2.waitKey(1)
                except cv2.error:
                    pass

                if elapsed >= hold_seconds:
                    print(f"✅ Face captured and verified! ({hold_seconds}s timer completed).")
                    break
            else:
                face_detected_time = None
                cv2.putText(frame, "Looking for face...", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                try:
                    cv2.imshow("Enrollment Preview (Module 7)", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\nUser cancelled enrollment.")
                        cv2.destroyAllWindows()
                        return False
                except cv2.error:
                    pass

        cv2.destroyAllWindows()

    if captured_embedding is None:
        print("❌ Enrollment failed: No face detected.")
        return False

    # 3. Check for Existing Duplicate Registered Face Vector (Module 5 & 9)
    print("\n[STEP 2] Checking Facial Identity Database for Duplicates...")
    existing_match = db_handler.search_embedding(captured_embedding, distance_threshold=0.40)
    if existing_match is not None:
        print("\n" + "!" * 75)
        print(f"⚠️  FACE ALREADY REGISTERED!")
        print(f"   Registered Person Name : '{existing_match.name}' (User ID: {existing_match.user_id})")
        print(f"   Similarity Confidence : {existing_match.confidence:.2f}%")
        print(f"   Cosine Distance       : {existing_match.distance:.6f}")
        print("!" * 75)
        print("❌ Registration aborted: This face is already enrolled in the system.\n")
        return False

    # 4. Terminal Prompt for User Name
    print("\n[STEP 3] Terminal Identity Input:")
    raw_name = input("  -> Enter the full name of the person: ").strip()

    if not raw_name:
        print("⚠️ Warning: Name cannot be empty. Setting name to 'Anonymous_User'.")
        raw_name = "Anonymous_User"

    sanitized_name = DiskEmbeddingStorage.sanitize_name(raw_name)

    # 5. Save Binary .npy File to Disk Storage (Module 6)
    print("\n[STEP 4] Persisting Binary Vector Files:")
    npy_path = disk_storage.save_embedding(sanitized_name, captured_embedding)
    print(f"  - Saved .npy file to: '{npy_path}'")

    # 6. Insert User Metadata & Vector BLOB into SQLite Database (Module 5)
    print("\n[STEP 5] Updating SQLite Database Schema:")
    user_id = db_handler.register_user(sanitized_name, captured_embedding)
    print(f"  - Registered in SQLite DB ('database/faces.db') under User ID: {user_id}")

    # 6. Display Enrollment Summary
    norm = np.linalg.norm(captured_embedding)
    sample_vals = ", ".join([f"{val:.3f}" for val in captured_embedding[:5]])

    print("\n" + "=" * 75)
    print("              REGISTRATION SUCCESSFUL — ENROLLMENT REPORT")
    print("=" * 75)
    print(f"  Person Name           : '{sanitized_name}'")
    print(f"  Database User ID      : {user_id}")
    print(f"  Vector Shape          : {captured_embedding.shape[0]} Float32 elements")
    print(f"  L2 Norm (Unit Length) : {norm:.6f}")
    print(f"  Embedding Sample      : [{sample_vals}, ...]")
    print(f"  Disk File Location    : '{npy_path}'")
    print(f"  SQLite DB File        : 'database/faces.db'")
    print("=" * 75)
    print("✅ Identity enrollment complete and ready for real-time recognition!")
    return True


if __name__ == "__main__":
    register_user_pipeline(hold_seconds=5)
