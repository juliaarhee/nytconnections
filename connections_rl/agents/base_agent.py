"""
Base Agent Interface

Abstract base class defining the interface all agents must implement.
"""

from abc import ABC, abstractmethod
from typing import Tuple


class BaseAgent(ABC):
    """
    Abstract base class for Connections-solving agents.
    
    All agents must implement the select_action method, which takes
    the current state and environment and returns a 4-tuple of word indices.
    """
    
    @abstractmethod
    def select_action(self, state: dict, env) -> Tuple[int, int, int, int]:
        """
        Select a group of 4 words to guess.
        
        Args:
            state: Current state dictionary containing:
                - remaining_words: list[str]
                - remaining_indices: list[int]
                - solved_categories: list[dict]
                - mistakes_used: int
                - max_mistakes: int
            env: The ConnectionsEnv instance (for accessing valid actions, etc.)
            
        Returns:
            Tuple of 4 integer indices into state["remaining_words"]
        """
        pass
    
    def reset(self) -> None:
        """
        Reset agent state between episodes.
        
        Override this if your agent maintains internal state across steps.
        """
        pass
    
    @property
    def name(self) -> str:
        """Return the agent's name for logging."""
        return self.__class__.__name__
    
    def __repr__(self) -> str:
        return f"{self.name}()"

