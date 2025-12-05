"""
Greedy Similarity Agent

Agent that uses semantic word embeddings to find groups of similar words.
"""

from typing import Tuple, Optional
import numpy as np

from .base_agent import BaseAgent
from connections_rl.embeddings import (
    encode_words,
    cluster_into_groups,
    get_group_coherence_score,
    pairwise_cosine_similarity,
    load_embedding_model,
)
from connections_rl.config import GREEDY_TOP_K_CANDIDATES, GREEDY_USE_CLUSTERING


class GreedySimilarityAgent(BaseAgent):
    """
    Agent that greedily selects word groups based on semantic similarity.
    
    Two modes:
    1. Clustering mode: Clusters all remaining words and picks the most coherent cluster
    2. Seed mode: For each word, finds the 3 most similar words and picks the best group
    
    Note: This basic version does NOT track failed guesses and may repeat mistakes.
    Use GreedyWithMemoryAgent for better within-episode learning.
    """
    
    def __init__(
        self,
        use_clustering: bool = GREEDY_USE_CLUSTERING,
        top_k_candidates: int = GREEDY_TOP_K_CANDIDATES,
        model=None,
        use_memory: bool = True,  # NEW: Enable memory by default
    ):
        """
        Initialize the greedy similarity agent.
        
        Args:
            use_clustering: If True, use clustering. If False, use seed expansion.
            top_k_candidates: Number of candidate groups to consider
            model: Pre-loaded embedding model (optional)
            use_memory: If True, remember failed guesses (default True)
        """
        self.use_clustering = use_clustering
        self.top_k_candidates = top_k_candidates
        self._model = model or load_embedding_model()
        self.use_memory = use_memory
        
        # Cache embeddings for current puzzle
        self._cached_words = None
        self._cached_embeddings = None
        
        # Memory to avoid repeating failed guesses
        self._failed_guesses = set() if use_memory else None
    
    def select_action(self, state: dict, env) -> Tuple[int, int, int, int]:
        """
        Select the most similar-looking group of 4 words.
        
        Args:
            state: Current state dictionary
            env: ConnectionsEnv instance
            
        Returns:
            Tuple of 4 indices representing the most coherent group
        """
        words = state["remaining_words"]
        n_words = len(words)
        
        if n_words < 4:
            raise RuntimeError(f"Not enough words remaining: {n_words}")
        
        # Get embeddings (use cache if same words)
        embeddings = self._get_embeddings(words)
        
        # If using memory, generate multiple candidates and filter
        if self.use_memory and self._failed_guesses:
            candidates = self._generate_candidates(embeddings, n_words)
            
            # Filter out previously failed guesses
            for candidate, score in candidates:
                word_set = frozenset(words[i] for i in candidate)
                if word_set not in self._failed_guesses:
                    self._current_guess = word_set
                    return candidate
            
            # If all candidates failed, fall back to random
            print("⚠️ All similarity-based candidates already tried! Trying random...")
            import random
            action = tuple(random.sample(range(n_words), 4))
            self._current_guess = frozenset(words[i] for i in action)
            return action
        
        # No memory or no failures yet - use standard selection
        if self.use_clustering:
            action = self._select_by_clustering(embeddings, n_words)
        else:
            action = self._select_by_seed_expansion(embeddings, n_words)
        
        if self.use_memory:
            self._current_guess = frozenset(words[i] for i in action)
        
        return action
    
    def _get_embeddings(self, words: list[str]) -> np.ndarray:
        """Get embeddings, using cache if available."""
        # Simple cache: only cache if exact same word list
        if self._cached_words == words:
            return self._cached_embeddings
        
        self._cached_words = list(words)
        self._cached_embeddings = encode_words(words, model=self._model)
        return self._cached_embeddings
    
    def _select_by_clustering(
        self,
        embeddings: np.ndarray,
        n_words: int
    ) -> Tuple[int, int, int, int]:
        """
        Select action by clustering remaining words.
        
        Clusters words into groups and picks the most coherent cluster
        that has exactly 4 words (or closest to 4).
        """
        # Determine number of groups
        n_groups = n_words // 4
        if n_groups < 1:
            n_groups = 1
        
        clusters = cluster_into_groups(embeddings, n_groups=n_groups)
        
        # Score each cluster by coherence
        best_cluster = None
        best_score = -float('inf')
        
        for cluster in clusters:
            if len(cluster) < 4:
                continue
            
            # If cluster has more than 4, take the 4 most coherent
            if len(cluster) > 4:
                cluster = self._refine_cluster(embeddings, cluster, target_size=4)
            
            score = get_group_coherence_score(embeddings, cluster)
            
            if score > best_score:
                best_score = score
                best_cluster = cluster
        
        if best_cluster is None:
            # Fallback: use seed expansion
            return self._select_by_seed_expansion(embeddings, n_words)
        
        return tuple(sorted(best_cluster[:4]))
    
    def _refine_cluster(
        self,
        embeddings: np.ndarray,
        cluster: list[int],
        target_size: int = 4
    ) -> list[int]:
        """Refine a cluster to exactly target_size by keeping most coherent subset."""
        if len(cluster) <= target_size:
            return cluster
        
        # Try all subsets of target_size and pick the most coherent
        from itertools import combinations
        
        best_subset = None
        best_score = -float('inf')
        
        for subset in combinations(cluster, target_size):
            score = get_group_coherence_score(embeddings, list(subset))
            if score > best_score:
                best_score = score
                best_subset = subset
        
        return list(best_subset)
    
    def _select_by_seed_expansion(
        self,
        embeddings: np.ndarray,
        n_words: int
    ) -> Tuple[int, int, int, int]:
        """
        Select action by expanding from each seed word.
        
        For each word, find the 3 most similar words and score the resulting group.
        Return the highest-scoring group.
        """
        sim_matrix = pairwise_cosine_similarity(embeddings)
        
        best_group = None
        best_score = -float('inf')
        
        for seed_idx in range(n_words):
            # Get similarities to seed (excluding self)
            sims = sim_matrix[seed_idx].copy()
            sims[seed_idx] = -float('inf')  # Exclude self
            
            # Get top 3 most similar
            top_3 = np.argsort(sims)[-3:]
            group = [seed_idx] + list(top_3)
            
            # Score the group
            score = get_group_coherence_score(embeddings, group)
            
            if score > best_score:
                best_score = score
                best_group = group
        
        return tuple(sorted(best_group))
    
    def _generate_candidates(
        self,
        embeddings: np.ndarray,
        n_words: int
    ) -> list[tuple[tuple, float]]:
        """Generate top-K candidate groups ranked by coherence."""
        sim_matrix = pairwise_cosine_similarity(embeddings)
        candidates = []
        
        for seed_idx in range(n_words):
            sims = sim_matrix[seed_idx].copy()
            sims[seed_idx] = -float('inf')
            
            top_3 = np.argsort(sims)[-3:]
            group = tuple(sorted([seed_idx] + list(top_3)))
            score = get_group_coherence_score(embeddings, list(group))
            
            if group not in [c[0] for c in candidates]:
                candidates.append((group, score))
        
        # Sort by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:self.top_k_candidates]
    
    def record_failure(self, words: list[str]):
        """Record a failed guess to avoid repeating it."""
        if self.use_memory:
            self._failed_guesses.add(frozenset(words))
    
    def reset(self) -> None:
        """Clear embedding cache between episodes."""
        self._cached_words = None
        self._cached_embeddings = None
        if self.use_memory:
            self._failed_guesses = set()
            self._current_guess = None
    
    @property
    def name(self) -> str:
        mode = "clustering" if self.use_clustering else "seed"
        return f"GreedySimilarityAgent({mode})"


class GreedyWithMemoryAgent(GreedySimilarityAgent):
    """
    Greedy agent that remembers failed guesses and avoids repeating them.
    
    This improves over the basic greedy agent by learning from mistakes
    within an episode.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._failed_guesses = set()
    
    def select_action(self, state: dict, env) -> Tuple[int, int, int, int]:
        """Select action while avoiding previously failed guesses."""
        words = state["remaining_words"]
        n_words = len(words)
        embeddings = self._get_embeddings(words)
        
        # Generate top-K candidate groups
        candidates = self._generate_candidates(embeddings, n_words)
        
        # Filter out previously failed guesses
        valid_candidates = []
        for candidate, score in candidates:
            # Convert to word set for comparison
            word_set = frozenset(words[i] for i in candidate)
            if word_set not in self._failed_guesses:
                valid_candidates.append((candidate, score))
        
        if not valid_candidates:
            # All candidates have been tried; fall back to random valid action
            action = env.get_valid_actions(top_k=1)[0]
            return tuple(action)
        
        # Return the best valid candidate
        best_candidate = valid_candidates[0][0]
        
        # Remember this guess (will be marked as failed if incorrect)
        self._current_guess_words = frozenset(words[i] for i in best_candidate)
        
        return best_candidate
    
    def _generate_candidates(
        self,
        embeddings: np.ndarray,
        n_words: int
    ) -> list[tuple[tuple, float]]:
        """Generate top-K candidate groups ranked by coherence."""
        sim_matrix = pairwise_cosine_similarity(embeddings)
        candidates = []
        
        for seed_idx in range(n_words):
            sims = sim_matrix[seed_idx].copy()
            sims[seed_idx] = -float('inf')
            
            top_3 = np.argsort(sims)[-3:]
            group = tuple(sorted([seed_idx] + list(top_3)))
            score = get_group_coherence_score(embeddings, list(group))
            
            if group not in [c[0] for c in candidates]:
                candidates.append((group, score))
        
        # Sort by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:self.top_k_candidates]
    
    def record_failure(self, words: frozenset):
        """Record a failed guess to avoid repeating it."""
        self._failed_guesses.add(words)
    
    def reset(self) -> None:
        """Clear memory between episodes."""
        super().reset()
        self._failed_guesses = set()
        self._current_guess_words = None
    
    @property
    def name(self) -> str:
        return "GreedyWithMemoryAgent"


if __name__ == "__main__":
    # Quick test
    from connections_rl.env import ConnectionsEnv
    from connections_rl.data import create_sample_puzzles
    
    puzzles = create_sample_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    agent = GreedySimilarityAgent(use_clustering=True)
    
    state = env.reset(puzzles[0])
    print("Testing GreedySimilarityAgent")
    print(f"Remaining words: {state['remaining_words']}")
    
    action = agent.select_action(state, env)
    print(f"Selected action: {action}")
    print(f"Selected words: {[state['remaining_words'][i] for i in action]}")

