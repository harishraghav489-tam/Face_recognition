# Module 1: Project Architecture

## Module Objective

This module explains the complete backend architecture for a real-time face registration and recognition system.

The system is a terminal-based Python application. It uses a webcam, detects faces using YOLO, generates face embeddings using ArcFace, stores registered users in SQLite, and recognizes people using cosine similarity.

No application GUI is required. The system is designed as a backend-style command-line project with clean module boundaries.

---

## Complete Project Architecture

The project has two main applications:

- `register.py`
- `recognize.py`

`register.py` is responsible for enrolling a new person.

`recognize.py` is responsible for recognizing people from the webcam in real time.

Both applications depend on reusable modules inside the `core/` package.

The architecture follows this principle:

```text
Application scripts coordinate the workflow.
Core modules perform specialized tasks.
Storage folders keep persistent data.
Model folders keep machine-learning model files.
Logs keep runtime records.
```

The system is intentionally modular so that camera handling, face detection, embedding generation, database access, and recognition logic are independent.

---

## Folder Structure

```text
Project/
│
├── register.py
├── recognize.py
│
├── core/
│   ├── __init__.py
│   ├── camera.py
│   ├── detector.py
│   ├── embedding.py
│   ├── recognizer.py
│   ├── database.py
│   ├── utils.py
│   └── config.py
│
├── database/
│   ├── people.db
│   └── embeddings/
│       ├── Person_1.npy
│       ├── Person_2.npy
│       └── Person_3.npy
│
├── models/
│   ├── yolov11-face.pt
│   └── arcface.onnx
│
├── logs/
│   ├── register.log
│   └── recognize.log
│
├── docs/
│   └── module_1_project_architecture.md
│
└── requirements.txt
```

---

## Responsibilities Of Every File

### `register.py`

`register.py` is the face registration application.

Its responsibility is to control the enrollment workflow:

- Open the webcam.
- Capture frames continuously.
- Detect faces using YOLO.
- Ensure exactly one face is visible.
- Wait for the user to press the save key.
- Crop the detected face.
- Generate an ArcFace embedding.
- Ask the user for a name.
- Save the embedding as a `.npy` file.
- Save metadata into SQLite.
- Print a success or failure message.

This file should not contain low-level YOLO, ArcFace, OpenCV camera, or SQLite implementation details. It should only orchestrate the workflow.

---

### `recognize.py`

`recognize.py` is the real-time face recognition application.

Its responsibility is to:

- Open the webcam.
- Detect faces in live frames.
- Crop each detected face.
- Generate ArcFace embeddings.
- Load stored embeddings from `database/embeddings/`.
- Compare live embeddings with stored embeddings.
- Find the highest cosine similarity.
- Print `Welcome <Person Name>` for recognized users.
- Print `Unknown Person` for unrecognized faces.

This file is also an orchestration layer. It connects camera, detector, embedder, recognizer, and database modules.

---

### `core/__init__.py`

This file marks `core/` as a Python package.

It allows imports such as:

```text
core.camera
core.detector
core.embedding
```

Architecturally, it defines `core/` as the reusable backend layer of the project.

---

### `core/camera.py`

`camera.py` owns webcam access.

Its responsibility is to:

- Open the camera.
- Check if the camera is available.
- Read frames from the webcam.
- Return each frame as an OpenCV image.
- Release the camera safely.

The rest of the system should not directly manage webcam hardware.

Input:

```text
Camera index
Frame width
Frame height
```

Output:

```text
OpenCV frame as NumPy array
```

---

### `core/detector.py`

`detector.py` owns face detection.

Its responsibility is to:

- Load the YOLO face detection model.
- Run YOLO inference on webcam frames.
- Return detected face bounding boxes.
- Filter low-confidence detections.
- Crop detected faces from the frame.

Input:

```text
Webcam frame
```

Output:

```text
Detected face bounding boxes
Face crops
Detection confidence scores
```

This module should not know anything about identity, names, SQLite, or cosine similarity.

---

### `core/embedding.py`

`embedding.py` owns face feature extraction.

Its responsibility is to:

- Load the ArcFace model.
- Preprocess cropped face images.
- Resize face crops to the expected ArcFace input size.
- Convert image format if required.
- Generate a 512-dimensional embedding.
- Normalize the embedding.
- Validate the embedding.

Input:

```text
Cropped face image
```

Output:

```text
512-dimensional face embedding
```

This module should not perform database writes or identity decisions.

---

### `core/recognizer.py`

`recognizer.py` owns identity matching.

Its responsibility is to:

- Load known embeddings.
- Compare a live embedding against stored embeddings.
- Compute cosine similarity.
- Find the highest similarity score.
- Apply the recognition threshold.
- Return either a recognized identity or unknown result.

Input:

```text
Live ArcFace embedding
Stored registered embeddings
Recognition threshold
```

Output:

```text
Recognized person name
Similarity score
Recognition status
```

This module is where the identity decision belongs.

---

### `core/database.py`

`database.py` owns SQLite persistence.

Its responsibility is to:

- Create the SQLite database.
- Create required tables.
- Store user metadata.
- Check duplicate names.
- Store recognition logs.
- Read or update metadata when needed.

The database stores metadata such as:

```text
ID
Name
Registration date
Registration time
Embedding file path
```

The embeddings themselves are stored as `.npy` files inside `database/embeddings/`.

---

### `core/utils.py`

`utils.py` contains shared helper logic.

Its responsibility is to:

- Create required folders.
- Validate person names.
- Generate timestamps.
- Build safe file paths.
- Validate embeddings.
- Normalize vectors.
- Configure logs.
- Clamp bounding boxes to frame boundaries.

This module should remain generic. It should not become a place for business logic.

---

### `core/config.py`

`config.py` centralizes project settings.

Its responsibility is to define:

- Project root path.
- Database path.
- Embedding folder path.
- YOLO model path.
- ArcFace model path.
- Log folder path.
- Camera index.
- Frame size.
- Detection confidence threshold.
- Recognition similarity threshold.
- Embedding dimension.

Centralized configuration prevents hardcoded values from being scattered across the codebase.

---

### `database/people.db`

This is the SQLite database file.

It stores structured metadata, not raw face images.

Example metadata:

```text
ID: 1
Name: Raghav
Registration Date: 2026-07-31
Registration Time: 22:30:10
Embedding Path: database/embeddings/Raghav.npy
```

---

### `database/embeddings/`

This folder stores registered face embeddings.

Each registered person has a `.npy` file.

Example:

```text
database/embeddings/Raghav.npy
database/embeddings/Priya.npy
database/embeddings/Amit.npy
```

Each file contains a numerical vector, usually:

```text
Shape: (512,)
Type: float32
```

---

### `models/yolov11-face.pt`

This is the YOLO face detection model.

It is responsible for finding face locations in an image.

Output:

```text
Bounding box coordinates
Confidence scores
```

---

### `models/arcface.onnx`

This is the ArcFace model.

It is responsible for converting a face crop into an identity embedding.

Output:

```text
512-dimensional embedding vector
```

---

### `logs/`

This folder stores application logs.

Recommended log files:

```text
logs/register.log
logs/recognize.log
```

Logs help diagnose:

- Camera errors.
- Model loading errors.
- Registration failures.
- Recognition events.
- Database errors.

---

### `requirements.txt`

This file lists Python dependencies.

Expected dependencies:

```text
opencv-python
numpy
onnxruntime
insightface
ultralytics
```

SQLite does not need to be installed separately because `sqlite3` is included in Python’s standard library.

---

## Why Modular Programming Is Used

Modular programming means dividing the system into independent files, where each file has one clear responsibility.

This project uses modular programming because face recognition has many different concerns:

- Camera access.
- Face detection.
- Face embedding.
- Similarity comparison.
- Database storage.
- Configuration.
- Logging.
- Input validation.

If all logic is placed inside one large file, the project becomes difficult to understand, debug, test, and upgrade.

With modular programming:

- `camera.py` can be tested without YOLO.
- `detector.py` can be improved without touching SQLite.
- `embedding.py` can switch from ONNX Runtime to another backend.
- `recognizer.py` can be optimized without changing registration.
- `database.py` can later move from SQLite to PostgreSQL.
- `config.py` can change thresholds without editing business logic.

This is a professional software engineering approach called separation of concerns.

---

## Data Flow

The complete system data flow is:

```text
Webcam
  ↓
OpenCV frame
  ↓
YOLO face detector
  ↓
Face bounding box
  ↓
Face crop
  ↓
ArcFace embedding model
  ↓
512-dimensional embedding
  ↓
Registration or recognition logic
```

During registration:

```text
512-dimensional embedding
  ↓
Save as .npy file
  ↓
Save metadata in SQLite
```

During recognition:

```text
512-dimensional live embedding
  ↓
Compare with stored embeddings
  ↓
Cosine similarity scores
  ↓
Best match
  ↓
Welcome user or mark unknown
```

---

## Registration Workflow

The registration workflow enrolls one new person.

```text
Start register.py
  ↓
Load configuration
  ↓
Create required folders
  ↓
Connect to SQLite
  ↓
Load YOLO face detector
  ↓
Load ArcFace embedding model
  ↓
Open webcam
  ↓
Capture frames continuously
  ↓
Detect faces using YOLO
  ↓
Check number of faces
  ↓
If exactly one face is visible, allow save
  ↓
User presses S
  ↓
Crop detected face
  ↓
Generate ArcFace embedding
  ↓
Ask user for name
  ↓
Validate name
  ↓
Check duplicate name
  ↓
Save embedding as database/embeddings/<name>.npy
  ↓
Save metadata into SQLite
  ↓
Print Registration Successful
  ↓
Release camera
  ↓
End
```

Important rule:

```text
Registration must require exactly one visible face.
```

If zero faces are visible, there is no identity to register.

If multiple faces are visible, the system cannot safely know which person should be registered.

---

## Recognition Workflow

The recognition workflow identifies people in real time.

```text
Start recognize.py
  ↓
Load configuration
  ↓
Create required folders
  ↓
Connect to SQLite
  ↓
Load YOLO face detector
  ↓
Load ArcFace embedding model
  ↓
Load all registered .npy embeddings
  ↓
Open webcam
  ↓
Capture frame
  ↓
Detect faces using YOLO
  ↓
For each detected face:
      Crop face
      Generate ArcFace embedding
      Compare with all stored embeddings
      Find highest similarity
      Apply threshold
      Print result
  ↓
Continue until user exits
  ↓
Release camera
  ↓
End
```

Unlike registration, recognition can support multiple faces in one frame.

Example:

```text
Face 1: Welcome Raghav
Face 2: Unknown Person
Face 3: Welcome Priya
```

Each face is processed independently.

---

## Why YOLO And ArcFace Are Separate

YOLO and ArcFace solve different problems.

YOLO answers:

```text
Where is the face?
```

ArcFace answers:

```text
Whose face is this?
```

YOLO is a detection model. It receives a full image and returns bounding boxes around faces.

ArcFace is an embedding model. It receives a cropped face and returns a numerical vector that represents identity.

They are separate because:

- Detection and recognition are different machine-learning tasks.
- YOLO does not produce identity embeddings.
- ArcFace expects a face crop, not a full camera scene.
- Each model can be upgraded independently.
- Debugging is easier when detection and recognition are separated.

The correct pipeline is:

```text
Full frame -> YOLO -> Face crop -> ArcFace -> Embedding -> Similarity comparison
```

---

## Why Embeddings Are Stored Instead Of Images

The system stores embeddings instead of raw face images because embeddings are better for recognition.

A face image is raw pixel data.

An embedding is a compact mathematical representation of identity.

Advantages of storing embeddings:

- Faster comparison.
- Less storage required.
- Better privacy than storing raw face photos.
- Directly usable with cosine similarity.
- Stable format for recognition.
- Avoids reprocessing images every time recognition starts.

Example size comparison:

```text
Raw image: may be hundreds of KB or several MB
Embedding: 512 float32 values = about 2 KB
```

Recognition does not need the original image. It only needs a vector that can be compared with another vector.

---

## Why SQLite Is Used

SQLite is used because this project is a local command-line application.

SQLite is appropriate because:

- It is built into Python.
- It stores data in a single file.
- It requires no database server.
- It is reliable for small and medium local applications.
- It supports SQL queries.
- It supports unique constraints.
- It supports structured metadata.

The system uses SQLite for metadata:

```text
ID
Name
Registration date
Registration time
Embedding path
Recognition logs
```

The system uses `.npy` files for embeddings because NumPy files are simple and fast for vector storage.

Together:

```text
SQLite = structured identity metadata
.npy files = numerical embedding vectors
```

---

## Future Scalability

This architecture can grow without being rewritten.

### More Registered Users

Current design:

```text
Load all .npy files
Compare query embedding with every stored embedding
```

This works well for hundreds or thousands of users.

For very large databases, the recognizer can be upgraded to:

```text
FAISS
Annoy
HNSW
Vector database
```

These systems perform faster nearest-neighbor search.

---

### Multiple Embeddings Per Person

A future version can store several embeddings for each person:

```text
Raghav_front.npy
Raghav_left.npy
Raghav_right.npy
Raghav_low_light.npy
```

This improves recognition under different angles and lighting.

The recognizer can then:

- Use the highest score.
- Use the average embedding.
- Use a per-person embedding cluster.

---

### Better Database Backend

SQLite can later be replaced with:

```text
PostgreSQL
MySQL
MongoDB
Cloud database
```

Because database logic is isolated in `database.py`, the rest of the system does not need major changes.

---

### Better Model Backend

YOLO can be replaced with:

```text
RetinaFace
SCRFD
MediaPipe Face Detection
```

ArcFace can be replaced with another face recognition model.

Because detection is isolated in `detector.py` and embedding is isolated in `embedding.py`, these upgrades are controlled and safe.

---

### GPU Acceleration

Future versions can use:

```text
CUDA
onnxruntime-gpu
TensorRT
OpenVINO
```

This can reduce detection and embedding latency.

---

### API Or Server Deployment

The current command-line application can later become:

```text
FastAPI backend
Flask API
Edge device service
Docker container
Attendance system backend
Access-control backend
```

The same core modules can be reused.

---

## Software Architecture Diagram

```text
                         ┌──────────────────────┐
                         │      config.py        │
                         │ Paths, thresholds,    │
                         │ camera settings       │
                         └──────────┬───────────┘
                                    │
             ┌──────────────────────┴──────────────────────┐
             │                                             │
     ┌───────▼────────┐                            ┌───────▼────────┐
     │  register.py   │                            │  recognize.py  │
     │ Enrollment app │                            │ Recognition app│
     └───────┬────────┘                            └───────┬────────┘
             │                                             │
             └──────────────────┬──────────────────────────┘
                                │
                         ┌──────▼──────┐
                         │  camera.py  │
                         │ Webcam I/O  │
                         └──────┬──────┘
                                │
                         ┌──────▼──────┐
                         │ detector.py │
                         │ YOLO Face   │
                         └──────┬──────┘
                                │
                         ┌──────▼──────┐
                         │ embedding.py│
                         │ ArcFace     │
                         └──────┬──────┘
                                │
              ┌─────────────────┴─────────────────┐
              │                                   │
      ┌───────▼────────┐                  ┌───────▼────────┐
      │  database.py   │                  │ recognizer.py  │
      │ SQLite metadata│                  │ Cosine match   │
      └───────┬────────┘                  └───────┬────────┘
              │                                   │
      ┌───────▼────────┐                  ┌───────▼────────┐
      │ people.db      │                  │ embeddings/    │
      │ metadata/logs  │                  │ .npy vectors   │
      └────────────────┘                  └────────────────┘
```

---

## Complete System Summary

This project is designed as a modular real-time face registration and recognition backend.

`register.py` enrolls users by detecting one face, generating an ArcFace embedding, saving the embedding as a `.npy` file, and storing metadata in SQLite.

`recognize.py` detects faces from the webcam, generates live embeddings, compares them with stored embeddings using cosine similarity, and prints either `Welcome <Person Name>` or `Unknown Person`.

YOLO is used only for face detection.

ArcFace is used only for identity embedding generation.

SQLite is used for structured metadata.

NumPy `.npy` files are used for efficient embedding storage.

The modular architecture makes the system easier to understand, test, debug, maintain, and scale.

