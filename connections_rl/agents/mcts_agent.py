"""
Monte Carlo Tree Search (MCTS) Agent

The primary agent for solving Connections puzzles using MCTS.
Uses domain-specific heuristics to prune the action space.
"""

import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
import numpy as np

from .base_agent import BaseAgent
from .greedy_similarity_agent import GreedySimilarityAgent
from .random_agent import RandomAgent
from connections_rl.embeddings import (
    encode_words,
    get_group_coherence_score,
    pairwise_cosine_similarity,
    rank_candidate_groups,
)
from connections_rl.config import (
    MCTS_NUM_SIMULATIONS,
    MCTS_EXPLORATION_CONSTANT,
    MCTS_MAX_ACTIONS_PER_NODE,
    MCTS_ROLLOUT_DEPTH,
    MCTS_ROLLOUT_POLICY,
)


@dataclass
class MCTSNode:
    """
    Node in the MCTS tree.
    
    Each node represents a game state (remaining words, mistakes, etc.)
    and tracks visit statistics for UCB selection.
    """
    state: dict  # Environment state snapshot
    parent: Optional["MCTSNode"] = None
    parent_action: Optional[tuple] = None
    children: Dict[tuple, "MCTSNode"] = field(default_factory=dict)
    visits: int = 0
    total_value: float = 0.0
    prior: float = 1.0  # Prior probability from heuristic
    
    @property
    def q_value(self) -> float:
        """Average value (mean return) of this node."""
        if self.visits == 0:
            return 0.0
        return self.total_value / self.visits
    
    def ucb_score(self, exploration_constant: float = 1.4) -> float:
        """
        Compute UCB1 score for node selection.
        
        UCB = Q(s,a) + c * sqrt(ln(N(parent)) / (1 + N(s,a)))
        """
        if self.parent is None:
            return 0.0
        
        if self.visits == 0:
            return float('inf')  # Encourage exploration of unvisited nodes
        
        exploitation = self.q_value
        exploration = exploration_constant * math.sqrt(
            math.log(self.parent.visits + 1) / (self.visits + 1)
        )
        
        # Add prior bias for promising actions
        prior_bonus = self.prior / (1 + self.visits) * 0.5
        
        return exploitation + exploration + prior_bonus
    
    def is_terminal(self) -> bool:
        """Check if this node represents a terminal state."""
        # Terminal if puzzle solved or out of mistakes
        if len(self.state["remaining_words"]) == 0:
            return True
        if self.state["mistakes_used"] >= self.state["max_mistakes"]:
            return True
        return False
    
    def is_fully_expanded(self, max_actions: int) -> bool:
        """Check if all candidate actions have been expanded."""
        return len(self.children) >= max_actions


class MCTSAgent(BaseAgent):
    """
    Monte Carlo Tree Search agent for Connections.
    
    Uses UCB1 for selection, domain-specific heuristics for action pruning,
    and configurable rollout policies.
    """
    
    def __init__(
        self,
        num_simulations: int = MCTS_NUM_SIMULATIONS,
        exploration_constant: float = MCTS_EXPLORATION_CONSTANT,
        max_actions_per_node: int = MCTS_MAX_ACTIONS_PER_NODE,
        rollout_depth: int = MCTS_ROLLOUT_DEPTH,
        rollout_policy: str = MCTS_ROLLOUT_POLICY,
        verbose: bool = False,
        use_memory: bool = True,  # NEW: Enable memory by default
    ):
        """
        Initialize the MCTS agent.
        
        Args:
            num_simulations: Number of MCTS iterations per move
            exploration_constant: UCB exploration term (c)
            max_actions_per_node: Maximum candidate actions to consider
            rollout_depth: Maximum steps in rollout simulation
            rollout_policy: 'random' or 'greedy'
            verbose: Print debug information
            use_memory: If True, remember failed guesses (default True)
        """
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant
        self.max_actions_per_node = max_actions_per_node
        self.rollout_depth = rollout_depth
        self.rollout_policy = rollout_policy
        self.verbose = verbose
        self.use_memory = use_memory
        
        # Rollout agents
        self._random_agent = RandomAgent()
        self._greedy_agent = GreedySimilarityAgent(use_clustering=False)
        
        # Memory to avoid repeating failed guesses
        self._failed_guesses = set() if use_memory else None
        
        # Statistics
        self._stats = {
            "total_simulations": 0,
            "avg_rollout_reward": 0.0,
        }
    
    def select_action(self, state: dict, env) -> Tuple[int, int, int, int]:
        """
        Select action using MCTS.
        
        Runs num_simulations iterations of MCTS and returns the action
        with the highest visit count.
        
        Args:
            state: Current state dictionary
            env: ConnectionsEnv instance
            
        Returns:
            Tuple of 4 indices representing the chosen group
        """
        # Create root node
        root = MCTSNode(state=state)
        
        # Pre-compute embeddings for remaining words
        words = state["remaining_words"]
        embeddings = encode_words(words)
        
        # Generate candidate actions for the root (will be reused)
        root_candidates = self._generate_candidate_actions(state, embeddings)
        
        # Run MCTS simulations
        for sim_idx in range(self.num_simulations):
            if self.verbose and sim_idx % 20 == 0:
                print(f"  MCTS simulation {sim_idx}/{self.num_simulations}")
            
            # Clone environment for simulation
            sim_env = env.clone()
            
            # Selection: traverse tree to a leaf
            node = root
            path = [node]
            
            while not node.is_terminal() and node.is_fully_expanded(self.max_actions_per_node):
                node = self._select_child(node)
                path.append(node)
            
            # Expansion: add a new child if not terminal
            if not node.is_terminal():
                child_node = self._expand(node, sim_env, embeddings, root_candidates if node == root else None)
                if child_node is not None:
                    path.append(child_node)
                    node = child_node
            
            # Simulation: rollout to estimate value
            value = self._simulate(node, sim_env)
            
            # Backpropagation: update statistics
            self._backpropagate(path, value)
        
        # Select best action (highest visit count)
        best_action = self._select_best_action(root)
        
        if self.verbose:
            self._print_root_stats(root)
        
        return best_action
    
    def _generate_candidate_actions(
        self,
        state: dict,
        embeddings: np.ndarray
    ) -> List[Tuple[tuple, float]]:
        """
        Generate candidate actions ranked by coherence score.
        
        Uses similarity heuristics to prune the action space to a
        manageable number of candidates. Filters out previously failed guesses.
        """
        words = state["remaining_words"]
        n_words = len(words)
        
        if n_words < 4:
            return []
        
        # Generate candidates using seed expansion
        sim_matrix = pairwise_cosine_similarity(embeddings)
        candidates = []
        seen_groups = set()
        
        for seed_idx in range(n_words):
            sims = sim_matrix[seed_idx].copy()
            sims[seed_idx] = -float('inf')
            
            # Get top 3 most similar
            top_3 = np.argsort(sims)[-3:]
            group = tuple(sorted([seed_idx] + list(top_3)))
            
            # Check if this group has been tried and failed
            if self.use_memory and self._failed_guesses:
                word_set = frozenset(words[i] for i in group)
                if word_set in self._failed_guesses:
                    continue  # Skip this candidate
            
            if group not in seen_groups:
                score = get_group_coherence_score(embeddings, list(group))
                candidates.append((group, score))
                seen_groups.add(group)
        
        # Also add some random candidates for diversity
        from itertools import combinations
        all_combos = list(combinations(range(n_words), 4))
        random.shuffle(all_combos)
        
        for combo in all_combos[:self.max_actions_per_node // 2]:
            # Check memory here too
            if self.use_memory and self._failed_guesses:
                word_set = frozenset(words[i] for i in combo)
                if word_set in self._failed_guesses:
                    continue
            
            if combo not in seen_groups:
                score = get_group_coherence_score(embeddings, list(combo))
                candidates.append((combo, score))
                seen_groups.add(combo)
        
        # Sort by score and take top-k
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:self.max_actions_per_node]
    
    def _select_child(self, node: MCTSNode) -> MCTSNode:
        """Select best child using UCB1."""
        best_child = None
        best_score = -float('inf')
        
        for child in node.children.values():
            score = child.ucb_score(self.exploration_constant)
            if score > best_score:
                best_score = score
                best_child = child
        
        return best_child
    
    def _expand(
        self,
        node: MCTSNode,
        env,
        embeddings: np.ndarray,
        precomputed_candidates: Optional[List] = None
    ) -> Optional[MCTSNode]:
        """Expand node by adding a new child."""
        if node.is_terminal():
            return None
        
        state = node.state
        words = state["remaining_words"]
        
        # Get candidates for this node
        if precomputed_candidates is not None:
            candidates = precomputed_candidates
        else:
            node_embeddings = encode_words(words)
            candidates = self._generate_candidate_actions(state, node_embeddings)
        
        # Find an unexpanded action
        for action, prior_score in candidates:
            if action not in node.children:
                # Simulate this action
                sim_env = env.clone()
                
                # Apply action to get next state
                try:
                    next_state, reward, done, info = sim_env.step(action)
                except Exception:
                    continue  # Invalid action, skip
                
                # Create child node
                child = MCTSNode(
                    state=next_state,
                    parent=node,
                    parent_action=action,
                    prior=prior_score,
                )
                
                node.children[action] = child
                return child
        
        return None
    
    def _simulate(self, node: MCTSNode, env) -> float:
        """
        Run rollout simulation from node to estimate value.
        
        Uses the configured rollout policy (random or greedy).
        """
        if node.is_terminal():
            # Return based on terminal state
            state = node.state
            if len(state["remaining_words"]) == 0:
                # Puzzle solved
                return 10.0
            else:
                # Game over (out of mistakes)
                return -10.0
        
        # Simulate from node's state
        total_reward = 0.0
        sim_env = env.clone()
        
        # Sync sim_env to node's state (already done by clone)
        rollout_agent = (
            self._greedy_agent if self.rollout_policy == "greedy"
            else self._random_agent
        )
        rollout_agent.reset()
        
        for step in range(self.rollout_depth):
            if sim_env.is_done:
                break
            
            try:
                state = sim_env._get_state()
                action = rollout_agent.select_action(state, sim_env)
                state, reward, done, info = sim_env.step(action)
                total_reward += reward
            except Exception:
                break
        
        return total_reward
    
    def _backpropagate(self, path: List[MCTSNode], value: float) -> None:
        """Propagate value back up the tree."""
        for node in reversed(path):
            node.visits += 1
            node.total_value += value
    
    def _select_best_action(self, root: MCTSNode) -> Tuple[int, int, int, int]:
        """Select the best action from root based on visit counts."""
        if not root.children:
            raise RuntimeError("No children to select from")
        
        best_action = None
        best_visits = -1
        
        for action, child in root.children.items():
            if child.visits > best_visits:
                best_visits = child.visits
                best_action = action
        
        return best_action
    
    def _print_root_stats(self, root: MCTSNode) -> None:
        """Print statistics about root node children."""
        print(f"\nMCTS Root Statistics (total visits: {root.visits})")
        print("-" * 60)
        
        # Sort children by visits
        sorted_children = sorted(
            root.children.items(),
            key=lambda x: x[1].visits,
            reverse=True
        )
        
        for action, child in sorted_children[:5]:
            print(
                f"  Action {action}: "
                f"visits={child.visits}, "
                f"Q={child.q_value:.3f}, "
                f"prior={child.prior:.3f}"
            )
    
    def record_failure(self, words: list[str]):
        """Record a failed guess to avoid repeating it."""
        if self.use_memory:
            self._failed_guesses.add(frozenset(words))
    
    def reset(self) -> None:
        """Reset agent state between episodes."""
        self._greedy_agent.reset()
        self._random_agent.reset()
        if self.use_memory:
            self._failed_guesses = set()
    
    @property
    def name(self) -> str:
        return f"MCTSAgent(n={self.num_simulations}, c={self.exploration_constant})"


class MCTSAgentWithTimeLimit(MCTSAgent):
    """
    MCTS agent with time-based iteration limit instead of fixed count.
    """
    
    def __init__(self, time_limit_seconds: float = 5.0, **kwargs):
        """
        Initialize time-limited MCTS agent.
        
        Args:
            time_limit_seconds: Maximum time per move in seconds
            **kwargs: Other MCTSAgent parameters
        """
        # Set high simulation count; will be bounded by time
        kwargs['num_simulations'] = 10000
        super().__init__(**kwargs)
        self.time_limit = time_limit_seconds
    
    def select_action(self, state: dict, env) -> Tuple[int, int, int, int]:
        """Select action with time limit."""
        start_time = time.time()
        
        root = MCTSNode(state=state)
        words = state["remaining_words"]
        embeddings = encode_words(words)
        root_candidates = self._generate_candidate_actions(state, embeddings)
        
        sim_count = 0
        while time.time() - start_time < self.time_limit:
            sim_env = env.clone()
            node = root
            path = [node]
            
            while not node.is_terminal() and node.is_fully_expanded(self.max_actions_per_node):
                node = self._select_child(node)
                path.append(node)
            
            if not node.is_terminal():
                child_node = self._expand(node, sim_env, embeddings, root_candidates if node == root else None)
                if child_node is not None:
                    path.append(child_node)
                    node = child_node
            
            value = self._simulate(node, sim_env)
            self._backpropagate(path, value)
            sim_count += 1
        
        if self.verbose:
            print(f"Completed {sim_count} simulations in {time.time() - start_time:.2f}s")
            self._print_root_stats(root)
        
        return self._select_best_action(root)
    
    @property
    def name(self) -> str:
        return f"MCTSAgent(t={self.time_limit}s)"


if __name__ == "__main__":
    # Quick test
    from connections_rl.env import ConnectionsEnv
    from connections_rl.data import create_sample_puzzles
    
    puzzles = create_sample_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    agent = MCTSAgent(num_simulations=50, verbose=True)
    
    state = env.reset(puzzles[0])
    print("Testing MCTSAgent")
    print(f"Remaining words: {state['remaining_words']}")
    
    action = agent.select_action(state, env)
    print(f"\nSelected action: {action}")
    print(f"Selected words: {[state['remaining_words'][i] for i in action]}")

