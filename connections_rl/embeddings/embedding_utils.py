"""
Embedding utilities for semantic word similarity.

Uses sentence-transformers (SBERT) for word embeddings, with fallback
to random embeddings if the model is unavailable.
"""

import numpy as np
from typing import Optional
import warnings

from connections_rl.config import (
    EMBEDDING_MODEL_NAME,
    USE_RANDOM_EMBEDDINGS_FALLBACK,
    RANDOM_EMBEDDING_DIM,
    RANDOM_SEED,
)


# Global model cache
_MODEL_CACHE = {}


def load_embedding_model(model_name: Optional[str] = None):
    """
    Load and cache the sentence-transformer model.
    
    Args:
        model_name: Name of the model to load. Defaults to config setting.
        
    Returns:
        SentenceTransformer model or None if unavailable
    """
    if model_name is None:
        model_name = EMBEDDING_MODEL_NAME
    
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        _MODEL_CACHE[model_name] = model
        return model
    except ImportError:
        warnings.warn(
            "sentence-transformers not installed. "
            "Install with: pip install sentence-transformers"
        )
        return None
    except Exception as e:
        warnings.warn(f"Failed to load embedding model: {e}")
        return None


def encode_words(
    words: list[str],
    model=None,
    normalize: bool = True
) -> np.ndarray:
    """
    Encode words into embedding vectors.
    
    Args:
        words: List of words to encode
        model: Pre-loaded SentenceTransformer model (optional)
        normalize: Whether to L2-normalize embeddings
        
    Returns:
        Embeddings array of shape (n_words, embedding_dim)
    """
    if model is None:
        model = load_embedding_model()
    
    if model is None:
        # Fallback to random embeddings
        if USE_RANDOM_EMBEDDINGS_FALLBACK:
            warnings.warn("Using random embeddings as fallback")
            return _random_embeddings(words, RANDOM_EMBEDDING_DIM)
        else:
            raise RuntimeError("Embedding model unavailable and fallback disabled")
    
    # Encode using SBERT
    embeddings = model.encode(words, convert_to_numpy=True, show_progress_bar=False)
    
    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-8)
    
    return embeddings


def _random_embeddings(words: list[str], dim: int) -> np.ndarray:
    """Generate deterministic random embeddings based on word content."""
    embeddings = []
    for word in words:
        # Use word hash as seed for reproducibility
        seed = hash(word) % (2**32)
        rng = np.random.RandomState(seed)
        emb = rng.randn(dim)
        emb = emb / np.linalg.norm(emb)
        embeddings.append(emb)
    return np.array(embeddings)


def pairwise_cosine_similarity(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix.
    
    Args:
        embeddings: Array of shape (n, d) with L2-normalized vectors
        
    Returns:
        Similarity matrix of shape (n, n) with values in [-1, 1]
    """
    # For normalized vectors, cosine similarity = dot product
    return embeddings @ embeddings.T


def find_most_similar_group(
    embeddings: np.ndarray,
    seed_idx: int,
    group_size: int = 4,
    exclude_indices: Optional[set[int]] = None
) -> list[int]:
    """
    Find the most similar words to a seed word.
    
    Args:
        embeddings: Word embeddings array
        seed_idx: Index of the seed word
        group_size: Number of words to include (including seed)
        exclude_indices: Indices to exclude from consideration
        
    Returns:
        List of word indices forming the group (including seed)
    """
    if exclude_indices is None:
        exclude_indices = set()
    
    n_words = len(embeddings)
    seed_emb = embeddings[seed_idx]
    
    # Compute similarities to seed
    similarities = embeddings @ seed_emb
    
    # Mask excluded indices
    for idx in exclude_indices:
        similarities[idx] = -np.inf
    
    # Get top-k indices (including seed)
    top_indices = np.argsort(similarities)[::-1][:group_size]
    
    return list(top_indices)


def cluster_into_groups(
    embeddings: np.ndarray,
    n_groups: int = 4,
    method: str = "agglomerative"
) -> list[list[int]]:
    """
    Cluster embeddings into groups using hierarchical clustering.
    
    Args:
        embeddings: Word embeddings array of shape (n_words, dim)
        n_groups: Number of groups to form
        method: Clustering method ('agglomerative' or 'kmeans')
        
    Returns:
        List of lists, where each inner list contains word indices
    """
    n_words = len(embeddings)
    
    if method == "agglomerative":
        try:
            from sklearn.cluster import AgglomerativeClustering
            
            # Use cosine distance (1 - similarity) for clustering
            clustering = AgglomerativeClustering(
                n_clusters=n_groups,
                metric="cosine",
                linkage="average"
            )
            labels = clustering.fit_predict(embeddings)
        except ImportError:
            warnings.warn("sklearn not available, falling back to greedy clustering")
            return _greedy_cluster(embeddings, n_groups)
    
    elif method == "kmeans":
        try:
            from sklearn.cluster import KMeans
            
            kmeans = KMeans(n_clusters=n_groups, random_state=RANDOM_SEED, n_init=10)
            labels = kmeans.fit_predict(embeddings)
        except ImportError:
            warnings.warn("sklearn not available, falling back to greedy clustering")
            return _greedy_cluster(embeddings, n_groups)
    
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    
    # Group indices by cluster label
    groups = [[] for _ in range(n_groups)]
    for idx, label in enumerate(labels):
        groups[label].append(idx)
    
    return groups


def _greedy_cluster(embeddings: np.ndarray, n_groups: int) -> list[list[int]]:
    """
    Simple greedy clustering fallback.
    
    For each group, pick a random seed and add the most similar words.
    """
    n_words = len(embeddings)
    words_per_group = n_words // n_groups
    
    sim_matrix = pairwise_cosine_similarity(embeddings)
    assigned = set()
    groups = []
    
    rng = np.random.RandomState(RANDOM_SEED)
    available = list(range(n_words))
    rng.shuffle(available)
    
    for g in range(n_groups):
        if len(available) == 0:
            break
            
        # Pick first unassigned as seed
        seed = None
        for idx in available:
            if idx not in assigned:
                seed = idx
                break
        
        if seed is None:
            break
        
        # Find most similar unassigned words
        group = [seed]
        assigned.add(seed)
        
        while len(group) < words_per_group and len(assigned) < n_words:
            # Compute average similarity to current group
            best_idx = None
            best_sim = -np.inf
            
            for idx in range(n_words):
                if idx in assigned:
                    continue
                avg_sim = np.mean([sim_matrix[idx, g_idx] for g_idx in group])
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_idx = idx
            
            if best_idx is not None:
                group.append(best_idx)
                assigned.add(best_idx)
        
        groups.append(group)
    
    return groups


class EmbeddingCache:
    """
    Cache for word embeddings to avoid recomputation.
    
    Useful when the same words appear across multiple puzzles or
    during MCTS simulations.
    """
    
    def __init__(self, model=None):
        self._cache = {}
        self._model = model
    
    def get_embeddings(self, words: list[str]) -> np.ndarray:
        """Get embeddings for words, using cache when available."""
        # Check if all words are cached
        if all(w in self._cache for w in words):
            return np.array([self._cache[w] for w in words])
        
        # Encode all words
        embeddings = encode_words(words, model=self._model)
        
        # Cache individual word embeddings
        for word, emb in zip(words, embeddings):
            self._cache[word] = emb
        
        return embeddings
    
    def clear(self):
        """Clear the cache."""
        self._cache = {}


def get_group_coherence_score(
    embeddings: np.ndarray,
    indices: list[int]
) -> float:
    """
    Compute coherence score for a group of words.
    
    Higher score = more similar words = more likely to be a valid category.
    
    Args:
        embeddings: All word embeddings
        indices: Indices of words in the group
        
    Returns:
        Coherence score (average pairwise similarity)
    """
    if len(indices) < 2:
        return 0.0
    
    group_embeddings = embeddings[indices]
    sim_matrix = pairwise_cosine_similarity(group_embeddings)
    
    # Average of upper triangle (excluding diagonal)
    n = len(indices)
    total_sim = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_sim += sim_matrix[i, j]
            count += 1
    
    return total_sim / max(count, 1)


def rank_candidate_groups(
    words: list[str],
    candidate_groups: list[tuple[int, ...]],
    embeddings: Optional[np.ndarray] = None
) -> list[tuple[tuple[int, ...], float]]:
    """
    Rank candidate groups by coherence score.
    
    Args:
        words: List of all words
        candidate_groups: List of 4-tuples of word indices
        embeddings: Pre-computed embeddings (optional)
        
    Returns:
        List of (group, score) tuples sorted by descending score
    """
    if embeddings is None:
        embeddings = encode_words(words)
    
    scored_groups = []
    for group in candidate_groups:
        score = get_group_coherence_score(embeddings, list(group))
        scored_groups.append((group, score))
    
    # Sort by descending score
    scored_groups.sort(key=lambda x: x[1], reverse=True)
    
    return scored_groups


if __name__ == "__main__":
    # Quick test
    test_words = ["cat", "dog", "car", "truck", "apple", "banana", "red", "blue"]
    print(f"Testing embeddings for: {test_words}")
    
    embeddings = encode_words(test_words)
    print(f"Embedding shape: {embeddings.shape}")
    
    sim_matrix = pairwise_cosine_similarity(embeddings)
    print(f"Similarity matrix shape: {sim_matrix.shape}")
    
    groups = cluster_into_groups(embeddings, n_groups=2)
    print(f"Clusters: {[[test_words[i] for i in g] for g in groups]}")

