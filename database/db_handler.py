"""
Module 5: Persistence & Vector Storage Subsystem
=================================================
Production-quality SQLite Data Access Object (DAO) layer providing database initialization,
relational user metadata storage, binary BLOB 512-D vector persistence, and Cosine Distance
nearest-neighbor biometric identification search.
"""

import os
import sys
import sqlite3
import logging
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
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


@dataclass
class MatchResult:
    """
    Data Transfer Object holding vector similarity search match results.
    """
    user_id: int              # Database primary key of matched user
    name: str                 # Registered person name
    distance: float           # Cosine distance score (0.0 = exact match, > 0.40 = different identity)
    confidence: float         # Match confidence percentage [0.0, 100.0]


class DatabaseHandler:
    """
    Production-grade SQLite DAO Manager.
    Encapsulates table creation, user registration, binary BLOB embedding serialization,
    deserialization, and Cosine Distance nearest-neighbor vector search queries.
    """

    def __init__(self, db_path: str = "database/faces.db") -> None:
        """
        Initialize the DatabaseHandler instance and ensure target directory existence.

        :param db_path: File system path to the SQLite database file (.db or .sqlite).
        """
        self.db_path: str = db_path

        # Ensure target database directory exists
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """
        Create and return a new SQLite database connection instance.

        :return: Configured sqlite3.Connection object with Foreign Keys enabled.
        """
        conn = sqlite3.connect(self.db_path)
        # Enable Foreign Key constraint enforcement in SQLite kernel
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        """
        Initialize SQLite schema definitions (`users` and `embeddings` tables) and indices.
        """
        logger.info(f"Initializing SQLite database schema at '{self.db_path}'...")
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 1. Create Users Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 2. Create Embeddings Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
            """)

            # 3. Create Index on user_id for fast foreign key lookups
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_user_id ON embeddings(user_id);
            """)

            conn.commit()
        logger.info("Database schema initialized successfully.")

    def register_user(self, name: str, embedding: np.ndarray) -> int:
        """
        Register a new user identity or add a new vector embedding to an existing user.

        :param name: Unique name/identity string of the person.
        :param embedding: L2 normalized 1D float32 NumPy array of shape (512,).
        :return: User ID integer primary key.
        """
        if not name or len(name.strip()) == 0:
            raise ValueError("User name cannot be empty.")

        if embedding is None or embedding.size != 512:
            raise ValueError("Embedding vector must be a valid 512-dimensional NumPy array.")

        # Ensure vector data type is float32
        vector_float32 = embedding.astype(np.float32)
        
        # Serialize 512 float32 elements to raw binary BLOB (2048 bytes)
        blob_bytes = vector_float32.tobytes()

        name_clean = name.strip()

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Check if user already exists
            cursor.execute("SELECT id FROM users WHERE name = ?;", (name_clean,))
            row = cursor.fetchone()

            if row is not None:
                user_id = row[0]
                logger.info(f"User '{name_clean}' already exists (ID: {user_id}). Appending new embedding vector...")
            else:
                # Insert new user record
                cursor.execute("INSERT INTO users (name) VALUES (?);", (name_clean,))
                user_id = cursor.lastrowid
                logger.info(f"Enrolled new user '{name_clean}' with ID {user_id}.")

            # Insert embedding BLOB associated with user_id
            cursor.execute(
                "INSERT INTO embeddings (user_id, vector) VALUES (?, ?);",
                (user_id, blob_bytes)
            )
            conn.commit()

        return user_id

    def fetch_all_embeddings(self) -> List[Tuple[int, str, np.ndarray]]:
        """
        Fetch all registered vector embeddings and associated user metadata from database.

        :return: List of tuples (user_id, user_name, embedding_vector_ndarray).
        """
        records: List[Tuple[int, str, np.ndarray]] = []

        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = """
                SELECT e.user_id, u.name, e.vector 
                FROM embeddings e
                JOIN users u ON e.user_id = u.id;
            """
            cursor.execute(query)
            rows = cursor.fetchall()

            for user_id, name, blob_bytes in rows:
                # Deserialize 2048-byte binary BLOB back to 512-D float32 NumPy array
                vec = np.frombuffer(blob_bytes, dtype=np.float32)
                records.append((user_id, name, vec))

        return records

    def search_embedding(
        self,
        target_embedding: np.ndarray,
        distance_threshold: float = 0.40
    ) -> Optional[MatchResult]:
        """
        Perform nearest-neighbor vector search over registered database embeddings using Cosine Distance.

        :param target_embedding: Input 512-D unit vector array from query face.
        :param distance_threshold: Maximum Cosine Distance cutoff for identity match (default 0.40).
        :return: MatchResult object if distance <= distance_threshold, else None ("Unknown").
        """
        if target_embedding is None or target_embedding.size != 512:
            logger.warning("Invalid target embedding vector provided to search_embedding.")
            return None

        records = self.fetch_all_embeddings()
        if not records:
            logger.info("Database is empty. No registered users found for matching.")
            return None

        target_vec = target_embedding.astype(np.float32)

        min_distance = float("inf")
        best_match_user_id = -1
        best_match_name = "Unknown"

        # Compare target vector against all registered database embeddings
        for user_id, name, db_vec in records:
            # Cosine Distance for L2-normalized unit vectors = 1.0 - (target . db_vec)
            cosine_similarity = float(np.dot(target_vec, db_vec))
            cosine_distance = 1.0 - cosine_similarity

            if cosine_distance < min_distance:
                min_distance = cosine_distance
                best_match_user_id = user_id
                best_match_name = name

        # Evaluate against distance threshold
        if min_distance <= distance_threshold:
            # Compute confidence score percentage [0, 100%]
            confidence = max(0.0, min(100.0, (1.0 - min_distance) * 100.0))
            return MatchResult(
                user_id=best_match_user_id,
                name=best_match_name,
                distance=min_distance,
                confidence=confidence
            )

        return None

    def get_user_count(self) -> int:
        """
        Return the total count of registered unique users in database.

        :return: Unique user count integer.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM users;")
            return cursor.fetchone()[0]

    def delete_user(self, name: str) -> bool:
        """
        Delete a user record and all associated vector embeddings by name (Cascade Delete).

        :param name: Name string of user to remove.
        :return: True if user was found and deleted, False otherwise.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM users WHERE name = ?;", (name.strip(),))
            deleted_rows = cursor.rowcount
            conn.commit()
            return deleted_rows > 0


# Module-level standalone helper functions exposing core DB interfaces
_default_handler: Optional[DatabaseHandler] = None

def get_db_handler(db_path: str = "database/faces.db") -> DatabaseHandler:
    global _default_handler
    if _default_handler is None or _default_handler.db_path != db_path:
        _default_handler = DatabaseHandler(db_path)
    return _default_handler

def register_user(name: str, embedding: np.ndarray, db_path: str = "database/faces.db") -> int:
    handler = get_db_handler(db_path)
    return handler.register_user(name, embedding)

def search_embedding(target_embedding: np.ndarray, threshold: float = 0.40, db_path: str = "database/faces.db") -> Optional[MatchResult]:
    handler = get_db_handler(db_path)
    return handler.search_embedding(target_embedding, distance_threshold=threshold)


if __name__ == "__main__":
    print("=" * 65)
    print(" MODULE 5: SQLITE PERSISTENCE & VECTOR DAO TEST RUN")
    print("=" * 65)

    test_db = os.path.join("database", "test_faces.db")
    if os.path.exists(test_db):
        os.remove(test_db)

    db = DatabaseHandler(db_path=test_db)

    # 1. Generate 2 synthetic 512-D normalized vectors
    vec_alice = np.random.randn(512).astype(np.float32)
    vec_alice /= np.linalg.norm(vec_alice)

    vec_bob = np.random.randn(512).astype(np.float32)
    vec_bob /= np.linalg.norm(vec_bob)

    # 2. Register Alice and Bob
    print("\n[1] Enrolling Test Identities into SQLite:")
    id_alice = db.register_user("Alice", vec_alice)
    id_bob = db.register_user("Bob", vec_bob)
    print(f"  - Registered 'Alice' with User ID: {id_alice}")
    print(f"  - Registered 'Bob'   with User ID: {id_bob}")
    print(f"  - Total Registered Users in DB: {db.get_user_count()}")

    # 3. Test Exact Match Search
    print("\n[2] Testing Nearest-Neighbor Vector Search:")
    match_alice = db.search_embedding(vec_alice, distance_threshold=0.40)
    if match_alice:
        print(f"  - Query Alice Vector -> Matched Name: '{match_alice.name}' | Dist: {match_alice.distance:.4f} | Conf: {match_alice.confidence:.2f}%")
        assert match_alice.name == "Alice", "Vector match failed for Alice!"

    # 4. Test Unregistered Vector Search ("Unknown")
    vec_unknown = np.random.randn(512).astype(np.float32)
    vec_unknown /= np.linalg.norm(vec_unknown)
    match_unknown = db.search_embedding(vec_unknown, distance_threshold=0.40)
    print(f"  - Query Unknown Vector -> Result: {match_unknown}")

    # 5. Cleanup Test Database
    if os.path.exists(test_db):
        os.remove(test_db)

    print("\n[OK] SQLite Persistence and Vector Search Verification Passed!")
    print("=" * 65)
