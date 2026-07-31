# core/__init__.py

## Module Objective
Mark `core/` as a Python package.

## Why This Module Exists
Python imports such as `from core.camera import Camera` work reliably when `core` is a package.

## Fit In The Architecture
All reusable backend modules live under `core/`. The package initializer is the package boundary.

## Workflow Diagram
```text
Python import system -> sees core/__init__.py -> treats core as package -> imports submodules
```

## Data Flow Diagram
```text
register.py / recognize.py -> core package -> core.camera, core.detector, core.embedding, core.database, core.recognizer
```

## Internal Processing
The file contains only a docstring. It performs no runtime work.

## Line-by-Line Explanation
- The docstring explains the package purpose. If removed, imports still work in modern Python, but the package becomes undocumented.

## Functions, Variables, Parameters
There are no functions, variables, or parameters.

## OpenCV, YOLO, ArcFace, SQLite Functions
None are used.

## Library Internals
Python creates a package module object for `core` and then resolves requested submodules.

## If Lines Are Removed
Removing the file may still work because Python supports namespace packages, but keeping it is clearer for beginners and tooling.

## Errors
Import errors can occur if the project is run from the wrong folder or if module names are misspelled.

## Memory And CPU Usage
Negligible.

## Optimization Opportunities
None needed.

## Complexity
Time: O(1). Space: O(1).

## Engineering Principles
Explicit package structure and readable project organization.

## Common Beginner Mistakes
- Deleting `__init__.py` and becoming confused by imports.
- Putting heavy startup logic in `__init__.py`.

## Best Practices
Keep package initializers lightweight.

## Interview Questions
1. What is a Python package?
2. What is a namespace package?
3. Why should `__init__.py` avoid heavy side effects?

## Mini Assignment
Add a package version string such as `__version__ = "0.1.0"`.

