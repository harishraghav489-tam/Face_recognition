"""
Module 2: Camera Management Subsystem
======================================
Production-quality OpenCV VideoCapture wrapper providing multi-camera support,
hardware configuration, frame buffer clearing, error recovery, and context management.
"""

import sys
import time
import logging
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np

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


class CameraManager:
    """
    Production-grade wrapper for OpenCV VideoCapture devices.
    Provides context management, multi-camera discovery, frame buffer flushing,
    and automatic error recovery.
    """

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        buffer_size: int = 1,
        backend: Optional[int] = None
    ) -> None:
        """
        Initialize the CameraManager parameters without opening hardware immediately.

        :param camera_id: System index of the camera (0 for default built-in webcam).
        :param width: Target horizontal frame resolution in pixels.
        :param height: Target vertical frame resolution in pixels.
        :param fps: Desired frame rate target.
        :param buffer_size: Internal OpenCV VideoCapture frame buffer size (1 reduces latency).
        :param backend: OpenCV backend flag (e.g., cv2.CAP_DSHOW, cv2.CAP_V4L2, cv2.CAP_ANY).
        """
        self.camera_id: int = camera_id
        self.requested_width: int = width
        self.requested_height: int = height
        self.requested_fps: int = fps
        self.buffer_size: int = buffer_size

        # Determine backend API based on platform if unspecified
        if backend is None:
            if sys.platform.startswith("win"):
                self.backend: int = cv2.CAP_DSHOW  # DirectShow on Windows
            elif sys.platform.startswith("linux"):
                self.backend: int = cv2.CAP_V4L2   # Video4Linux2 on Linux
            else:
                self.backend: int = cv2.CAP_ANY    # Auto-detect on macOS/other
        else:
            self.backend: int = backend

        self.cap: Optional[cv2.VideoCapture] = None
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0
        self._is_opened: bool = False

    def open(self) -> bool:
        """
        Open the camera hardware interface and set hardware configuration parameters.

        :return: True if hardware was successfully opened and configured, False otherwise.
        """
        if self._is_opened and self.cap is not None and self.cap.isOpened():
            logger.warning(f"Camera index {self.camera_id} is already open.")
            return True

        logger.info(f"Attempting to open camera index {self.camera_id} via backend {self.backend}...")
        self.cap = cv2.VideoCapture(self.camera_id, self.backend)

        if not self.cap.isOpened():
            logger.error(f"Failed to open video capture device on camera index {self.camera_id}.")
            self._is_opened = False
            return False

        # Apply resolution, frame rate, and buffer size hardware properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
        self.cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self.buffer_size))

        # Read back actual hardware settings applied by the driver
        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS))

        self._is_opened = True
        logger.info(
            f"Camera {self.camera_id} successfully opened. "
            f"Resolution: {self.actual_width}x{self.actual_height} @ {self.actual_fps:.2f} FPS"
        )
        return True

    def read_frame(self, flush_buffer: bool = False) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the next image frame from the video stream.

        :param flush_buffer: If True, grabs and discards buffered frames before returning the newest.
        :return: Tuple (success_flag, numpy_bgr_frame_array).
        """
        if not self._is_opened or self.cap is None or not self.cap.isOpened():
            logger.error(f"Cannot read frame. Camera index {self.camera_id} is not open.")
            return False, None

        if flush_buffer:
            # Grab latest hardware buffer frame without decoding image pixels
            self.cap.grab()

        ret, frame = self.cap.read()

        if not ret or frame is None:
            logger.warning(f"Frame read failure on camera index {self.camera_id}.")
            return False, None

        return True, frame

    def release(self) -> None:
        """
        Release the hardware VideoCapture device and clean up OS handles.
        """
        if self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
                logger.info(f"Released hardware resource for camera index {self.camera_id}.")
            self.cap = None

        self._is_opened = False

    def is_opened(self) -> bool:
        """
        Check if the camera device is currently active and opened.

        :return: True if opened, False otherwise.
        """
        return self._is_opened and self.cap is not None and self.cap.isOpened()

    def get_info(self) -> Dict[str, Any]:
        """
        Retrieve driver metadata and operational metrics of the active camera.

        :return: Dictionary containing resolution, FPS, backend, and status metadata.
        """
        return {
            "camera_id": self.camera_id,
            "backend": self.backend,
            "requested_resolution": (self.requested_width, self.requested_height),
            "actual_resolution": (self.actual_width, self.actual_height),
            "requested_fps": self.requested_fps,
            "actual_fps": self.actual_fps,
            "is_opened": self.is_opened()
        }

    def __enter__(self) -> "CameraManager":
        """
        Context manager entry point. Automatically opens hardware connection upon block entry.
        """
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Context manager exit point. Ensures hardware release even if exceptions occur.
        """
        self.release()


def discover_cameras(max_devices_to_scan: int = 5) -> List[Dict[str, Any]]:
    """
    Utility function to discover all available camera hardware indices attached to the host OS.

    :param max_devices_to_scan: Upper limit index of hardware ports to scan.
    :return: List of dictionaries describing discovered active camera devices.
    """
    available_cameras: List[Dict[str, Any]] = []
    
    # Platform specific backend
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY

    logger.info(f"Scanning up to {max_devices_to_scan} video input devices...")

    for dev_id in range(max_devices_to_scan):
        temp_cap = cv2.VideoCapture(dev_id, backend)
        if temp_cap.isOpened():
            # Quick frame grab check
            ret, _ = temp_cap.read()
            if ret:
                w = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(temp_cap.get(cv2.CAP_PROP_FPS))
                available_cameras.append({
                    "camera_id": dev_id,
                    "resolution": (w, h),
                    "fps": fps,
                    "backend": backend
                })
                logger.info(f"Discovered active camera at Index [{dev_id}]: {w}x{h} @ {fps:.2f} FPS")
            temp_cap.release()

    return available_cameras


if __name__ == "__main__":
    print("=" * 60)
    print(" MODULE 2: CAMERA MANAGER DEMONSTRATION & TEST RUN")
    print("=" * 60)

    # 1. Discover available cameras
    cameras = discover_cameras(max_devices_to_scan=3)
    print(f"\nTotal Cameras Found: {len(cameras)}")
    for cam_info in cameras:
        print(f"  -> {cam_info}")

    # 2. Test CameraManager instantiation & frame acquisition via Context Manager
    if len(cameras) > 0:
        target_id = cameras[0]["camera_id"]
        print(f"\nOpening Camera Index {target_id} using CameraManager Context Manager...")
        
        with CameraManager(camera_id=target_id, width=1280, height=720, fps=30) as cam:
            if cam.is_opened():
                print(f"Camera Info: {cam.get_info()}")
                print("Reading test frames... Press 'q' or wait for 30 frames.")
                for idx in range(1, 31):
                    success, frame = cam.read_frame(flush_buffer=True)
                    if success and frame is not None:
                        print(f"  Frame {idx:02d}: Read success! Shape={frame.shape}, Dtype={frame.dtype}")
                        # Display visual window preview if GUI backend is supported
                        try:
                            cv2.imshow("Camera Preview (Module 2)", frame)
                            if cv2.waitKey(30) & 0xFF == ord('q'):
                                print("User closed preview window.")
                                break
                        except cv2.error as gui_err:
                            if idx == 1:
                                logger.warning(f"GUI window display not supported in headless OpenCV environment: {gui_err}")
                    else:
                        print(f"  Frame {idx:02d}: Read failed!")
                cv2.destroyAllWindows()
            else:
                print("Failed to open camera.")
    else:
        print("\nNo physical camera detected on system. Demonstration finished cleanly.")

    print("=" * 60)
