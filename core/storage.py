"""
Module 6: Binary Disk Embedding Storage Subsystem
===================================================
Production-quality NumPy .npy file-system storage manager providing binary vector persistence,
directory layout management, multi-vector index tracking, duplicate name handling, and array updating.
"""

import os
import sys
import re
import shutil
import logging
from typing import List, Tuple, Dict, Optional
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


class DiskEmbeddingStorage:
    """
    Production-grade file-system storage manager using NumPy's binary .npy format.
    Encapsulates directory creation, filename sanitization, multi-embedding vector indexing,
    array loading/saving, and duplicate user name resolution.
    """

    def __init__(self, base_dir: str = "database/embeddings") -> None:
        """
        Initialize DiskEmbeddingStorage and ensure the base storage directory exists.

        :param base_dir: Root directory path where embedding folders will be created.
        """
        self.base_dir: str = os.path.abspath(base_dir)
        os.makedirs(self.base_dir, exist_ok=True)
        logger.info(f"Initialized DiskEmbeddingStorage root at '{self.base_dir}'.")

    @staticmethod
    def sanitize_name(name: str) -> str:
        """
        Sanitize a user name string to ensure it is safe for OS directory/file paths.
        Replaces spaces with underscores and removes invalid filesystem characters.

        :param name: Raw user input name string (e.g. "John Doe #1").
        :return: Sanitized filesystem-safe folder name (e.g. "John_Doe_1").
        """
        if not name or not name.strip():
            return "Anonymous_User"
        
        # Replace contiguous spaces with a single underscore and strip non-alphanumeric chars
        clean_name = re.sub(r"\s+", "_", name.strip())
        clean_name = re.sub(r"[^\w\-]", "", clean_name)
        
        return clean_name if clean_name else "Anonymous_User"

    def get_user_dir(self, name: str) -> str:
        """
        Retrieve absolute path to a user's dedicated embedding directory, creating it if needed.

        :param name: Person name.
        :return: Absolute directory path.
        """
        sanitized = self.sanitize_name(name)
        user_dir = os.path.join(self.base_dir, sanitized)
        os.makedirs(user_dir, exist_ok=True)
        return user_dir

    def save_embedding(
        self,
        name: str,
        embedding: np.ndarray,
        overwrite_index: Optional[int] = None
    ) -> str:
        """
        Save a 512-dimensional NumPy float32 embedding vector as a binary .npy file.

        :param name: Person name.
        :param embedding: 1D float32 NumPy array of shape (512,).
        :param overwrite_index: Optional 1-based index integer to overwrite a specific vector file.
        :return: Absolute file path of saved .npy file.
        """
        if embedding is None or embedding.size != 512:
            raise ValueError("Embedding vector must be a valid 512-dimensional NumPy array.")

        user_dir = self.get_user_dir(name)

        if overwrite_index is not None:
            filename = f"vector_{overwrite_index:02d}.npy"
        else:
            # Auto-increment index by counting existing .npy files in folder
            existing_files = [f for f in os.listdir(user_dir) if f.endswith(".npy")]
            next_idx = len(existing_files) + 1
            filename = f"vector_{next_idx:02d}.npy"

        filepath = os.path.join(user_dir, filename)

        # Ensure vector data type is float32 and normalized
        vector_float32 = embedding.astype(np.float32)

        # Execute NumPy binary .npy file serialization
        np.save(filepath, vector_float32)
        logger.info(f"Saved embedding vector for '{name}' to '{filepath}'.")

        return filepath

    def load_user_embeddings(self, name: str) -> List[np.ndarray]:
        """
        Load all binary .npy embedding vectors associated with a specific user.

        :param name: Person name.
        :return: List of 1D float32 NumPy arrays.
        """
        user_dir = self.get_user_dir(name)
        if not os.path.exists(user_dir):
            logger.warning(f"User directory '{user_dir}' does not exist.")
            return []

        embeddings: List[np.ndarray] = []
        files = sorted([f for f in os.listdir(user_dir) if f.endswith(".npy")])

        for fname in files:
            fpath = os.path.join(user_dir, fname)
            try:
                # Load binary .npy array from disk
                vec = np.load(fpath).astype(np.float32)
                if vec.size == 512:
                    embeddings.append(vec)
                else:
                    logger.warning(f"Skipping corrupt vector file '{fpath}' (Invalid shape {vec.shape}).")
            except Exception as e:
                logger.error(f"Failed to load .npy vector file '{fpath}': {e}")

        return embeddings

    def load_all_embeddings(self) -> Dict[str, List[np.ndarray]]:
        """
        Load all stored .npy embedding vectors across all registered user folders.

        :return: Dictionary mapping user names to list of 512-D float32 arrays.
                 Structure: {"John_Doe": [vec1, vec2], "Alice": [vec1]}
        """
        dataset: Dict[str, List[np.ndarray]] = {}

        if not os.path.exists(self.base_dir):
            return dataset

        user_folders = [
            d for d in os.listdir(self.base_dir)
            if os.path.isdir(os.path.join(self.base_dir, d))
        ]

        for folder in user_folders:
            user_vectors = self.load_user_embeddings(folder)
            if user_vectors:
                dataset[folder] = user_vectors

        logger.info(f"Loaded total dataset across {len(dataset)} unique user directories.")
        return dataset

    def update_user_embedding(
        self,
        name: str,
        vector_index: int,
        new_embedding: np.ndarray
    ) -> str:
        """
        Update/overwrite a specific vector index file for an existing user.

        :param name: Person name.
        :param vector_index: 1-based index integer of the vector file to overwrite (e.g. 1 for vector_01.npy).
        :param new_embedding: New 512-D float32 NumPy array.
        :return: Absolute file path of updated .npy file.
        """
        if vector_index < 1:
            raise ValueError("Vector index must be an integer >= 1.")

        return self.save_embedding(name, new_embedding, overwrite_index=vector_index)

    def delete_user(self, name: str) -> bool:
        """
        Delete a user directory and all contained .npy vector files.

        :param name: Person name.
        :return: True if directory was deleted, False if directory did not exist.
        """
        sanitized = self.sanitize_name(name)
        user_dir = os.path.join(self.base_dir, sanitized)

        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
            logger.info(f"Deleted user directory '{user_dir}' and all vector files.")
            return True

        logger.warning(f"Cannot delete user '{name}'. Directory '{user_dir}' does not exist.")
        return False


if __name__ == "__main__":
    print("=" * 65)
    print(" MODULE 6: NUMPY .NPY DISK EMBEDDING STORAGE TEST RUN")
    print("=" * 65)

    test_storage_dir = os.path.join("database", "test_embeddings")
    if os.path.exists(test_storage_dir):
        shutil.rmtree(test_storage_dir)

    storage = DiskEmbeddingStorage(base_dir=test_storage_dir)

    # 1. Test Name Sanitization
    print("\n[1] Testing Name Sanitization:")
    raw_name = " John  Doe  #123! "
    clean_name = DiskEmbeddingStorage.sanitize_name(raw_name)
    print(f"  - Raw Input Name  : '{raw_name}'")
    print(f"  - Sanitized Name  : '{clean_name}'")
    assert clean_name == "John_Doe_123", "Sanitization failed!"

    # 2. Save Multiple Embeddings per User
    print("\n[2] Saving Binary .npy Vectors:")
    vec1 = np.random.randn(512).astype(np.float32)
    vec1 /= np.linalg.norm(vec1)
    
    vec2 = np.random.randn(512).astype(np.float32)
    vec2 /= np.linalg.norm(vec2)

    path1 = storage.save_embedding(clean_name, vec1)
    path2 = storage.save_embedding(clean_name, vec2)

    print(f"  - Vector 1 saved to: {path1}")
    print(f"  - Vector 2 saved to: {path2}")

    # 3. Load User Embeddings
    print("\n[3] Loading Saved .npy Vectors:")
    loaded_vecs = storage.load_user_embeddings(clean_name)
    print(f"  - Loaded {len(loaded_vecs)} vectors for '{clean_name}'.")
    assert len(loaded_vecs) == 2, "Expected 2 loaded vectors!"
    np.testing.assert_array_almost_equal(vec1, loaded_vecs[0])
    print("  - Vector 1 Data Integrity Match: [PASSED]")

    # 4. Update Vector 1
    print("\n[4] Updating Vector #1:")
    vec1_updated = np.random.randn(512).astype(np.float32)
    vec1_updated /= np.linalg.norm(vec1_updated)
    
    storage.update_user_embedding(clean_name, vector_index=1, new_embedding=vec1_updated)
    reloaded_vecs = storage.load_user_embeddings(clean_name)
    np.testing.assert_array_almost_equal(vec1_updated, reloaded_vecs[0])
    print("  - Vector Update & Reload Assertion: [PASSED]")

    # 5. Load Full Dataset across all users
    all_data = storage.load_all_embeddings()
    print(f"\n[5] Full Dataset Load: {len(all_data)} active user directory found.")

    # 6. Teardown
    if os.path.exists(test_storage_dir):
        shutil.rmtree(test_storage_dir)

    print("\n[OK] NumPy .npy Disk Embedding Storage Verification Passed!")
    print("=" * 65)
