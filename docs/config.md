# core/config.py

## Module Objective
This module stores all project constants: paths, camera settings, model settings, thresholds, and log names.

## Why This Module Exists
Configuration belongs in one place so the rest of the application does not hardcode paths or magic numbers.

## Fit In The Architecture
`register.py`, `recognize.py`, and every core module read settings from `config.py`.

## Workflow Diagram
```text
Application starts -> imports config -> reads constants -> passes constants to modules
```

## Data Flow Diagram
```text
config.py -> camera.py: camera index, frame size
config.py -> detector.py: YOLO model path, confidence
config.py -> embedding.py: ArcFace model path, input size
config.py -> database.py: SQLite path
config.py -> recognizer.py: threshold, embedding directory
```

## Internal Processing
The file resolves the project root with `Path(__file__).resolve().parent.parent`, then builds all other paths from that root.

## Line-by-Line Explanation
- `from pathlib import Path`: imports an object-oriented path class. Without it, path building would use fragile strings.
- `PROJECT_ROOT`: absolute project folder. If removed, all relative paths become harder to control.
- `DATABASE_DIR`, `EMBEDDING_DIR`, `DATABASE_PATH`: define where identities and embeddings live.
- `MODELS_DIR`, `YOLO_MODEL_PATH`, `ARCFACE_MODEL_PATH`: define required model files.
- `LOG_DIR`, `REGISTER_LOG_PATH`, `RECOGNIZE_LOG_PATH`: define logging destinations.
- `CAMERA_INDEX`, `FRAME_WIDTH`, `FRAME_HEIGHT`: configure webcam capture.
- `DETECTION_CONFIDENCE`: minimum YOLO confidence accepted.
- `RECOGNITION_THRESHOLD`: cosine similarity cutoff.
- `REGISTRATION_SAMPLES`: reserved for multi-sample enrollment.
- `ARCFACE_INPUT_SIZE`: ArcFace typically expects 112x112 aligned face images.
- `EMBEDDING_DIM`: expected vector length.
- `WINDOW_REGISTER`, `WINDOW_RECOGNIZE`: OpenCV preview window names.

## Functions, Variables, Parameters
This module has no functions or parameters. Every upper-case name is a constant.

## Library Internals
`pathlib.Path` stores path parts safely and formats them correctly for Windows. It avoids manual `"\\"` string handling.

## Errors
Wrong paths cause `FileNotFoundError` when detector or embedder loads models. Wrong camera index causes camera startup failure.

## Memory And CPU Usage
Negligible. Only small strings and `Path` objects are stored.

## Optimization Opportunities
Move environment-specific values to `.env` or CLI flags for deployments.

## Complexity
Time: O(1). Space: O(1).

## Engineering Principles
Centralized configuration, single source of truth, low coupling.

## Common Beginner Mistakes
- Hardcoding model paths in many files.
- Using relative paths that break when running from another directory.
- Choosing a threshold without testing.

## Best Practices
Keep constants readable, typed by naming convention, and derived from a stable root path.

## Interview Questions
1. Why is centralized configuration useful?
2. Why use `Path` instead of string concatenation?
3. What happens if the recognition threshold is too low?

## Mini Assignment
Add CLI support later so `--threshold 0.7` overrides `RECOGNITION_THRESHOLD`.

