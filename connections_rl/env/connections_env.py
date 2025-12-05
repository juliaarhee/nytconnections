"""
NYT Connections Game Environment

A Gym-style environment for the NYT Connections word puzzle game.
Supports RL-style interaction with state, action, reward, done API.
"""

import copy
import random
from itertools import combinations
from typing import Optional

from connections_rl.config import (
    MAX_MISTAKES,
    WORDS_PER_PUZZLE,
    WORDS_PER_CATEGORY,
    REWARD_CORRECT_GROUP,
    REWARD_WRONG_GUESS,
    REWARD_ONE_AWAY,
    REWARD_PUZZLE_SOLVED,
    REWARD_GAME_OVER,
    RANDOM_SEED,
    USE_SHAPED_REWARDS,
)
from connections_rl.data import load_puzzles


class ConnectionsEnv:
    """
    Environment for the NYT Connections game.
    
    The game presents 16 words and the player must find 4 hidden groups
    of 4 related words each. The player has at most 4 wrong guesses.
    
    API follows Gym-style conventions:
        state = env.reset(puzzle)
        next_state, reward, done, info = env.step(action)
    
    State representation:
        {
            "remaining_words": list[str],
            "remaining_indices": list[int],  # Original indices in puzzle
            "solved_categories": list[dict],
            "mistakes_used": int,
            "max_mistakes": int,
        }
    
    Action: tuple of 4 ints representing indices into remaining_words
    """
    
    def __init__(
        self,
        puzzles: Optional[list[dict]] = None,
        max_mistakes: int = MAX_MISTAKES,
        random_seed: Optional[int] = RANDOM_SEED,
    ):
        """
        Initialize the environment.
        
        Args:
            puzzles: List of puzzle dicts. If None, loads from default location.
            max_mistakes: Maximum wrong guesses allowed (default 4)
            random_seed: Seed for random puzzle selection
        """
        self.puzzles = puzzles if puzzles is not None else load_puzzles()
        self.max_mistakes = max_mistakes
        
        if random_seed is not None:
            random.seed(random_seed)
        
        # Current episode state
        self._puzzle = None
        self._remaining_indices = []  # Indices in original puzzle.words
        self._solved_categories = []
        self._mistakes_used = 0
        self._done = False
        
        # Mapping from original word index to category
        self._word_to_category = {}
    
    def reset(self, puzzle: Optional[dict] = None) -> dict:
        """
        Reset the environment for a new episode.
        
        Args:
            puzzle: Specific puzzle to use. If None, samples randomly.
            
        Returns:
            Initial state dictionary
        """
        if puzzle is None:
            if len(self.puzzles) == 0:
                raise ValueError("No puzzles available")
            puzzle = random.choice(self.puzzles)
        
        self._puzzle = puzzle
        self._remaining_indices = list(range(len(puzzle["words"])))
        self._solved_categories = []
        self._mistakes_used = 0
        self._done = False
        
        # Build word -> category mapping
        self._word_to_category = {}
        for cat_idx, category in enumerate(puzzle["categories"]):
            for word in category["words"]:
                word_idx = puzzle["words"].index(word)
                self._word_to_category[word_idx] = cat_idx
        
        return self._get_state()
    
    def step(self, action: tuple) -> tuple[dict, float, bool, dict]:
        """
        Execute an action (guess a group of 4 words).
        
        Args:
            action: Tuple of 4 ints, indices into remaining_words (0 to n-1)
            
        Returns:
            (next_state, reward, done, info) tuple
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")
        
        # Validate action
        action = tuple(action)
        if len(action) != WORDS_PER_CATEGORY:
            raise ValueError(f"Action must have {WORDS_PER_CATEGORY} indices, got {len(action)}")
        
        if len(set(action)) != len(action):
            raise ValueError(f"Action indices must be unique: {action}")
        
        n_remaining = len(self._remaining_indices)
        for idx in action:
            if not (0 <= idx < n_remaining):
                raise ValueError(f"Action index {idx} out of range [0, {n_remaining})")
        
        # Map action indices to original puzzle indices
        original_indices = [self._remaining_indices[i] for i in action]
        
        # Check if the guessed group matches a category
        categories = set(self._word_to_category[idx] for idx in original_indices)
        
        if len(categories) == 1:
            # Correct! All 4 words belong to the same category
            cat_idx = categories.pop()
            category = self._puzzle["categories"][cat_idx]
            
            # Remove words from remaining
            for orig_idx in original_indices:
                self._remaining_indices.remove(orig_idx)
            
            # Mark category as solved
            self._solved_categories.append(category)
            
            # Check if puzzle is complete
            puzzle_solved = len(self._solved_categories) == len(self._puzzle["categories"])
            
            if puzzle_solved:
                reward = REWARD_CORRECT_GROUP + REWARD_PUZZLE_SOLVED
                self._done = True
            else:
                reward = REWARD_CORRECT_GROUP
            
            info = {
                "result": "correct",
                "category": category["label"],
                "words": [self._puzzle["words"][i] for i in original_indices],
                "categories_remaining": len(self._puzzle["categories"]) - len(self._solved_categories),
            }
        
        else:
            # Incorrect guess
            self._mistakes_used += 1
            
            # Check for "one away" (3 words from same category)
            category_counts = {}
            for orig_idx in original_indices:
                cat = self._word_to_category[orig_idx]
                category_counts[cat] = category_counts.get(cat, 0) + 1
            
            one_away = max(category_counts.values()) == 3
            
            # Apply shaped rewards if enabled
            if USE_SHAPED_REWARDS and one_away:
                base_reward = REWARD_ONE_AWAY  # -0.25 for "one away"
            else:
                base_reward = REWARD_WRONG_GUESS  # -1.0 for all other mistakes
            
            if self._mistakes_used >= self.max_mistakes:
                reward = base_reward + REWARD_GAME_OVER
                self._done = True
            else:
                reward = base_reward
            
            info = {
                "result": "incorrect",
                "one_away": one_away,
                "words": [self._puzzle["words"][i] for i in original_indices],
            }
        
        info["mistakes_used"] = self._mistakes_used
        info["mistakes_remaining"] = self.max_mistakes - self._mistakes_used
        info["puzzle_solved"] = len(self._solved_categories) == len(self._puzzle["categories"])
        
        return self._get_state(), reward, self._done, info
    
    def _get_state(self) -> dict:
        """Get current state representation."""
        return {
            "remaining_words": [self._puzzle["words"][i] for i in self._remaining_indices],
            "remaining_indices": list(self._remaining_indices),
            "solved_categories": list(self._solved_categories),
            "mistakes_used": self._mistakes_used,
            "max_mistakes": self.max_mistakes,
        }
    
    def get_valid_actions(self, top_k: Optional[int] = None) -> list[tuple]:
        """
        Get all valid 4-word combinations.
        
        Args:
            top_k: If provided, only return top_k actions (sampled randomly).
                   Useful when action space is too large.
                   
        Returns:
            List of 4-tuples of indices into remaining_words
        """
        n = len(self._remaining_indices)
        if n < WORDS_PER_CATEGORY:
            return []
        
        all_actions = list(combinations(range(n), WORDS_PER_CATEGORY))
        
        if top_k is not None and len(all_actions) > top_k:
            random.shuffle(all_actions)
            return all_actions[:top_k]
        
        return all_actions
    
    def get_remaining_words(self) -> list[str]:
        """Get list of remaining words."""
        return [self._puzzle["words"][i] for i in self._remaining_indices]
    
    def clone(self) -> "ConnectionsEnv":
        """
        Create a deep copy of the environment.
        
        Useful for MCTS simulations.
        """
        new_env = ConnectionsEnv(
            puzzles=self.puzzles,
            max_mistakes=self.max_mistakes,
            random_seed=None  # Don't reseed
        )
        new_env._puzzle = self._puzzle  # Puzzle is read-only, share reference
        new_env._remaining_indices = list(self._remaining_indices)
        new_env._solved_categories = copy.deepcopy(self._solved_categories)
        new_env._mistakes_used = self._mistakes_used
        new_env._done = self._done
        new_env._word_to_category = self._word_to_category  # Read-only
        
        return new_env
    
    def render(self, mode: str = "human") -> str:
        """
        Render the current game state.
        
        Args:
            mode: Rendering mode ('human' for console output)
            
        Returns:
            String representation of the game state
        """
        lines = []
        lines.append("=" * 50)
        lines.append("NYT CONNECTIONS")
        lines.append("=" * 50)
        
        # Show remaining words in a grid
        words = self.get_remaining_words()
        if words:
            lines.append("\nRemaining words:")
            # Display in grid format
            for i, word in enumerate(words):
                prefix = f"  {i:2d}. "
                lines.append(f"{prefix}{word}")
        else:
            lines.append("\n[All words used]")
        
        # Show solved categories
        if self._solved_categories:
            lines.append("\nSolved categories:")
            for cat in self._solved_categories:
                lines.append(f"  ✓ {cat['label']}: {', '.join(cat['words'])}")
        
        # Show mistakes
        mistakes_display = "❌" * self._mistakes_used + "⬜" * (self.max_mistakes - self._mistakes_used)
        lines.append(f"\nMistakes: {mistakes_display} ({self._mistakes_used}/{self.max_mistakes})")
        
        if self._done:
            if len(self._solved_categories) == len(self._puzzle["categories"]):
                lines.append("\n🎉 PUZZLE SOLVED!")
            else:
                lines.append("\n💀 GAME OVER - Too many mistakes!")
        
        lines.append("=" * 50)
        
        output = "\n".join(lines)
        if mode == "human":
            print(output)
        return output
    
    @property
    def current_puzzle(self) -> Optional[dict]:
        """Get the current puzzle (read-only access)."""
        return self._puzzle
    
    @property
    def is_done(self) -> bool:
        """Check if the episode is done."""
        return self._done
    
    @property
    def num_remaining_words(self) -> int:
        """Get number of remaining words."""
        return len(self._remaining_indices)
    
    @property
    def num_solved_categories(self) -> int:
        """Get number of solved categories."""
        return len(self._solved_categories)


def play_episode(env: ConnectionsEnv, agent, puzzle: Optional[dict] = None, verbose: bool = False) -> dict:
    """
    Run a complete episode with an agent.
    
    Args:
        env: The environment
        agent: Agent with select_action(state, env) method
        puzzle: Optional specific puzzle to use
        verbose: Whether to print game state
        
    Returns:
        Episode result dictionary
    """
    state = env.reset(puzzle)
    agent.reset()
    
    total_reward = 0.0
    num_guesses = 0
    
    if verbose:
        env.render()
    
    while not env.is_done:
        action = agent.select_action(state, env)
        state, reward, done, info = env.step(action)
        total_reward += reward
        num_guesses += 1
        
        # Record failures for agents with memory
        if info['result'] == 'incorrect' and hasattr(agent, 'record_failure'):
            agent.record_failure(info['words'])
        
        if verbose:
            print(f"\nGuess {num_guesses}: {info['words']}")
            print(f"Result: {info['result']}")
            if info.get("one_away"):
                print("(One away!)")
            env.render()
    
    return {
        "success": env.num_solved_categories == 4,
        "num_guesses": num_guesses,
        "num_correct": env.num_solved_categories,
        "num_mistakes": env._mistakes_used,
        "total_reward": total_reward,
    }


if __name__ == "__main__":
    # Quick test
    from connections_rl.data import create_sample_puzzles
    
    puzzles = create_sample_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    
    state = env.reset()
    env.render()
    
    # Make a random guess
    actions = env.get_valid_actions(top_k=5)
    action = actions[0]
    print(f"\nGuessing indices: {action}")
    
    state, reward, done, info = env.step(action)
    print(f"Result: {info['result']}, Reward: {reward}")
    env.render()

