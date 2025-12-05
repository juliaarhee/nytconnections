"""
Random Agent

Baseline agent that selects random groups of 4 words.
"""

import random
from typing import Tuple

from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """
    Baseline agent that makes random guesses.
    
    Uniformly samples from all valid 4-word combinations.
    """
    
    def __init__(self, seed: int = None):
        """
        Initialize the random agent.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        if seed is not None:
            random.seed(seed)
    
    def select_action(self, state: dict, env) -> Tuple[int, int, int, int]:
        """
        Select a random group of 4 words.
        
        Args:
            state: Current state dictionary
            env: ConnectionsEnv instance
            
        Returns:
            Tuple of 4 random indices
        """
        valid_actions = env.get_valid_actions()
        
        if not valid_actions:
            raise RuntimeError("No valid actions available")
        
        action = random.choice(valid_actions)
        return tuple(action)
    
    def reset(self) -> None:
        """Reset is a no-op for random agent."""
        pass

