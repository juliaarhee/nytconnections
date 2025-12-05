"""Embedding utilities for semantic similarity."""

from .embedding_utils import (
    load_embedding_model,
    encode_words,
    pairwise_cosine_similarity,
    find_most_similar_group,
    cluster_into_groups,
    EmbeddingCache,
    get_group_coherence_score,
    rank_candidate_groups,
)

__all__ = [
    "load_embedding_model",
    "encode_words",
    "pairwise_cosine_similarity",
    "find_most_similar_group",
    "cluster_into_groups",
    "EmbeddingCache",
    "get_group_coherence_score",
    "rank_candidate_groups",
]
