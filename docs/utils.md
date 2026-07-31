# core/utils.py

## Module Objective
Provide shared helpers for directories, logging, timestamps, name validation, embedding files, embedding validation, normalization, and bounding boxes.

## Why This Module Exists
These tasks are reused across modules but are not camera, detector, database, or recognition logic.

## Fit In The Architecture
`utils.py` supports the whole system while avoiding circular dependencies.

## Workflow Diagram
```text
Input value -> utility validation/conversion -> clean value returned to caller
```

## Data Flow Diagram
```text
register.py -> validate_person_name -> safe name
embedding.py -> normalize_embedding -> cosine-ready vector
detector.py -> clamp_bbox -> valid crop coordinates
database/recognize -> current_date_time -> metadata
```

## Internal Processing
The module validates user input, creates folders, configures `logging`, stores embeddings with NumPy, loads embeddings, checks vector shape, and clamps coordinates.

## Line-by-Line Explanation
- `from __future__ import annotations`: delays type evaluation. Removing it can break some forward references on older Python versions.
- `import logging`: needed for file logs.
- `import re`: validates names with a regular expression.
- `from datetime import datetime`: creates date/time metadata.
- `from pathlib import Path`: used in type hints and file paths.
- `import numpy as np`: required for `.npy` files and vector math.
- `from . import config`: reads shared paths and dimensions.
- `SAFE_NAME_RE`: allows only letters, numbers, `_`, and `-`. Removing it allows unsafe filenames.

## Function Explanations
- `ensure_directories()`: creates `database`, `database/embeddings`, and `logs`. Uses `mkdir(parents=True, exist_ok=True)`, which creates missing parent folders and does not fail if a folder already exists.
- `setup_logger(name, log_path)`: creates one file logger. `FileHandler` writes logs to disk; `Formatter` controls log text. The `if not logger.handlers` guard prevents duplicate log lines.
- `current_date_time()`: returns date and time strings for SQLite.
- `validate_person_name(name)`: strips whitespace and validates a safe filename. Raises `ValueError` for empty or dangerous input.
- `embedding_path_for_name(name)`: maps a validated name to `database/embeddings/<name>.npy`.
- `save_embedding_file(path, embedding)`: writes a float32 vector with `np.save`.
- `load_embedding_file(path)`: loads a `.npy` file with `np.load`.
- `validate_embedding(embedding, dim)`: checks shape, finite values, and non-zero norm.
- `normalize_embedding(embedding)`: divides by vector norm so cosine similarity can be a dot product.
- `clamp_bbox(bbox, frame_shape)`: keeps coordinates inside image boundaries and rejects invalid boxes.

## Variables And Parameters
- `name`: raw or validated user identity string.
- `log_path`: destination for logs.
- `embedding`: NumPy vector expected to have 512 values.
- `dim`: expected embedding length.
- `bbox`: `(x1, y1, x2, y2)`.
- `frame_shape`: image dimensions from OpenCV.

## OpenCV, YOLO, ArcFace, SQLite Functions
This module does not call OpenCV, YOLO, ArcFace, or SQLite directly. It prepares data those systems need.

## Library Internals
`np.save` writes a header with dtype/shape plus binary array data. `np.linalg.norm` computes the Euclidean length by summing squares and taking a square root.

## If Lines Are Removed
Removing validation may allow path traversal like `../name`. Removing normalization makes cosine scores inconsistent.

## Errors
Invalid names raise `ValueError`; unreadable `.npy` files raise NumPy errors; bad boxes raise `ValueError`.

## Memory And CPU Usage
Embedding operations use about 2 KB per 512-float32 vector. CPU usage is tiny compared with YOLO and ArcFace.

## Optimization Opportunities
Batch-load embeddings once and avoid repeated disk reads during recognition.

## Complexity
Name validation: O(length of name). Embedding validation/normalization: O(512), effectively O(1).

## Engineering Principles
Input validation, reuse, defensive programming, single responsibility.

## Common Beginner Mistakes
- Saving raw user input as filenames.
- Comparing unnormalized embeddings.
- Ignoring NaN values.

## Best Practices
Validate before saving, normalize before comparison, and keep utilities generic.

## Interview Questions
1. Why should embeddings be L2-normalized?
2. Why should names be restricted before becoming filenames?
3. What is the difference between `np.save` and writing text?

## Mini Assignment
Add a function that converts spaces in names to underscores before validation.

