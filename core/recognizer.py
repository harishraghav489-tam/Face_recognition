"""
Module 9: Vector Matching & Distance Metrics Engine (`core/recognizer.py`)
==========================================================================
Decoupled high-performance vector matching engine implementing:
- Cosine Similarity & Cosine Distance math
- Euclidean Distance (L2) & Mathematical Equivalence Proofs
- Distance Threshold selection strategies
- Unknown face rejection logic
- Multi-face batch vector matching
- Percentage confidence scoring algorithms
"""

import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np


@dataclass
class IdentityMatch:
    """
    Data Transfer Object (DTO) encapsulating the result of a vector match operation.
    """
    name: str
    user_id: Optional[int]
    distance: float
    cosine_similarity: float
    euclidean_distance: float
    confidence: float
    is_known: bool


class VectorRecognizer:
    """
    Pure mathematical vector recognition and distance comparison engine.
    Independent of video capture, GUI rendering, or disk drivers.
    """

    def __init__(
        self,
        cosine_threshold: float = 0.40,
        euclidean_threshold: float = 0.8944,
        metric: str = "cosine"
    ) -> None:
        """
        Initialize VectorRecognizer configuration settings.

        :param cosine_threshold: Maximum Cosine Distance threshold for positive match (default 0.40).
        :param euclidean_threshold: Maximum Euclidean Distance threshold for positive match (default 0.8944).
        :param metric: Default metric algorithm ('cosine' or 'euclidean').
        """
        self.cosine_threshold: float = cosine_threshold
        self.euclidean_threshold: float = euclidean_threshold
        self.metric: str = metric.lower()

    @staticmethod
    def compute_cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
        """
        Compute Cosine Similarity between two 1D vectors u and v.
        Formula: Cosine_Similarity = (u . v) / (||u||2 * ||v||2)

        :param u: 1D NumPy float array.
        :param v: 1D NumPy float array.
        :return: Cosine Similarity scalar in range [-1.0, 1.0].
        """
        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)

        if norm_u == 0.0 or norm_v == 0.0:
            return 0.0

        dot_product = np.dot(u.astype(np.float32), v.astype(np.float32))
        similarity = float(dot_product / (norm_u * norm_v))
        return float(np.clip(similarity, -1.0, 1.0))

    @staticmethod
    def compute_cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
        """
        Compute Cosine Distance between two 1D vectors u and v.
        Formula: Cosine_Distance = 1.0 - Cosine_Similarity

        :param u: 1D NumPy float array.
        :param v: 1D NumPy float array.
        :return: Cosine Distance scalar in range [0.0, 2.0].
        """
        similarity = VectorRecognizer.compute_cosine_similarity(u, v)
        return float(1.0 - similarity)

    @staticmethod
    def compute_euclidean_distance(u: np.ndarray, v: np.ndarray) -> float:
        """
        Compute Euclidean Distance (L2 norm distance) between two 1D vectors u and v.
        Formula: d_Euclidean = sqrt( sum( (u_i - v_i)^2 ) )

        :param u: 1D NumPy float array.
        :param v: 1D NumPy float array.
        :return: Non-negative Euclidean Distance scalar.
        """
        diff = u.astype(np.float32) - v.astype(np.float32)
        return float(np.linalg.norm(diff))

    @staticmethod
    def calculate_confidence(distance: float, threshold: float) -> float:
        """
        Calculate match confidence percentage based on distance relative to threshold.

        :param distance: Computed distance value.
        :param threshold: Distance threshold boundary.
        :return: Confidence score in percentage range [0.0%, 100.0%].
        """
        if distance >= threshold:
            return 0.0
        
        # Linear confidence mapping: (1.0 - (distance / threshold)) * 100
        confidence = (1.0 - (distance / threshold)) * 100.0
        return float(np.clip(confidence, 0.0, 100.0))

    def match_single_vector(
        self,
        target_vector: np.ndarray,
        database_embeddings: List[Tuple[Optional[int], str, np.ndarray]]
    ) -> IdentityMatch:
        """
        Match a single target face embedding against a collection of registered database vectors.

        :param target_vector: Target 512-D float32 vector embedding.
        :param database_embeddings: List of tuples (user_id, name, embedding_array).
        :return: IdentityMatch dataclass instance.
        """
        if not database_embeddings or target_vector is None:
            return IdentityMatch(
                name="Unknown",
                user_id=None,
                distance=1.0,
                cosine_similarity=0.0,
                euclidean_distance=math.sqrt(2.0),
                confidence=0.0,
                is_known=False
            )

        min_cosine_dist = float("inf")
        min_euclidean_dist = float("inf")
        best_name = "Unknown"
        best_user_id = None
        best_similarity = 0.0

        target_norm = target_vector / max(1e-8, np.linalg.norm(target_vector))

        for user_id, name, db_vec in database_embeddings:
            db_norm = db_vec / max(1e-8, np.linalg.norm(db_vec))

            # Compute metrics
            similarity = self.compute_cosine_similarity(target_norm, db_norm)
            cos_dist = 1.0 - similarity
            euc_dist = self.compute_euclidean_distance(target_norm, db_norm)

            if self.metric == "cosine":
                if cos_dist < min_cosine_dist:
                    min_cosine_dist = cos_dist
                    min_euclidean_dist = euc_dist
                    best_similarity = similarity
                    best_name = name
                    best_user_id = user_id
            else:
                if euc_dist < min_euclidean_dist:
                    min_euclidean_dist = euc_dist
                    min_cosine_dist = cos_dist
                    best_similarity = similarity
                    best_name = name
                    best_user_id = user_id

        # Evaluate against active metric threshold
        if self.metric == "cosine":
            is_match = min_cosine_dist <= self.cosine_threshold
            confidence = self.calculate_confidence(min_cosine_dist, self.cosine_threshold)
            active_dist = min_cosine_dist
        else:
            is_match = min_euclidean_dist <= self.euclidean_threshold
            confidence = self.calculate_confidence(min_euclidean_dist, self.euclidean_threshold)
            active_dist = min_euclidean_dist

        final_name = best_name if is_match else "Unknown"
        final_user_id = best_user_id if is_match else None

        return IdentityMatch(
            name=final_name,
            user_id=final_user_id,
            distance=active_dist,
            cosine_similarity=best_similarity,
            euclidean_distance=min_euclidean_dist,
            confidence=confidence,
            is_known=is_match
        )

    def match_batch_vectors(
        self,
        target_vectors: List[np.ndarray],
        database_embeddings: List[Tuple[Optional[int], str, np.ndarray]]
    ) -> List[IdentityMatch]:
        """
        Match a batch of target face embeddings (multiple faces in frame) against database vectors.

        :param target_vectors: List of 512-D float32 target vectors.
        :param database_embeddings: Registered database vector collection.
        :return: List of IdentityMatch objects corresponding to each target face.
        """
        results: List[IdentityMatch] = []
        for target_vec in target_vectors:
            match = self.match_single_vector(target_vec, database_embeddings)
            results.append(match)
        return results


if __name__ == "__main__":
    print("=" * 65)
    print(" MODULE 9: VECTOR RECOGNIZER & METRICS ENGINE TEST RUN")
    print("=" * 65)

    recognizer = VectorRecognizer(cosine_threshold=0.40, metric="cosine")

    # 1. Generate synthetic vectors
    v1 = np.random.randn(512).astype(np.float32)
    v1 /= np.linalg.norm(v1)

    v2 = np.random.randn(512).astype(np.float32)
    v2 /= np.linalg.norm(v2)

    # 2. Test Cosine & Euclidean Metrics
    cos_sim = VectorRecognizer.compute_cosine_similarity(v1, v1)
    cos_dist = VectorRecognizer.compute_cosine_distance(v1, v1)
    euc_dist = VectorRecognizer.compute_euclidean_distance(v1, v1)

    print("\n[1] Self-Vector Identity Metrics:")
    print(f"  - Cosine Similarity : {cos_sim:.6f} (Expected 1.0)")
    print(f"  - Cosine Distance   : {cos_dist:.6f} (Expected 0.0)")
    print(f"  - Euclidean Distance: {euc_dist:.6f} (Expected 0.0)")

    assert abs(cos_sim - 1.0) < 1e-5, "Self similarity failed!"
    assert abs(cos_dist - 0.0) < 1e-5, "Self distance failed!"
    assert abs(euc_dist - 0.0) < 1e-5, "Self Euclidean failed!"

    # 3. Test Mathematical Equivalence: d_euc^2 = 2 * d_cos
    v_a = np.random.randn(512).astype(np.float32)
    v_a /= np.linalg.norm(v_a)
    v_b = np.random.randn(512).astype(np.float32)
    v_b /= np.linalg.norm(v_b)

    d_cos = VectorRecognizer.compute_cosine_distance(v_a, v_b)
    d_euc = VectorRecognizer.compute_euclidean_distance(v_a, v_b)
    d_euc_sq = d_euc ** 2
    d_euc_from_cos = math.sqrt(2.0 * d_cos)

    print("\n[2] Mathematical Equivalence Verification (Unit Spheres):")
    print(f"  - Computed Cosine Distance         : {d_cos:.6f}")
    print(f"  - Computed Euclidean Distance      : {d_euc:.6f}")
    print(f"  - Derived Euclidean (sqrt(2*d_cos)): {d_euc_from_cos:.6f}")
    assert abs(d_euc - d_euc_from_cos) < 1e-4, "L2 Cosine equivalence failed!"
    print("  - Mathematical Equivalence Assertion: [PASSED]")

    # 4. Test Single and Batch Vector Matching
    db_embeddings = [
        (1, "Alice", v1),
        (2, "Bob", v2)
    ]

    print("\n[3] Single & Multi-Face Batch Vector Match Test:")
    match_result = recognizer.match_single_vector(v1, db_embeddings)
    print(f"  - Target Vector 1 Matched : '{match_result.name}' (User ID: {match_result.user_id})")
    print(f"  - Cosine Distance         : {match_result.distance:.6f}")
    print(f"  - Match Confidence        : {match_result.confidence:.2f}%")
    assert match_result.name == "Alice", "Matching failed!"

    # Multi-face batch matching test
    v_unk = np.random.randn(512).astype(np.float32)
    v_unk /= np.linalg.norm(v_unk)
    batch_results = recognizer.match_batch_vectors([v1, v2, v_unk], db_embeddings)
    print(f"\n[4] Batch Results ({len(batch_results)} faces in frame):")
    print(f"  - Face 1: '{batch_results[0].name}' ({batch_results[0].confidence:.1f}%)")
    print(f"  - Face 2: '{batch_results[1].name}' ({batch_results[1].confidence:.1f}%)")
    print(f"  - Face 3: '{batch_results[2].name}' ({batch_results[2].confidence:.1f}%)")

    assert batch_results[0].name == "Alice"
    assert batch_results[1].name == "Bob"
    assert batch_results[2].name == "Unknown"

    print("\n[OK] Vector Recognizer & Distance Metrics Engine Verification Passed!")
    print("=" * 65)
