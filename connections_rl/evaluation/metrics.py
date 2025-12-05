"""
Evaluation metrics for Connections agents.

Provides dataclasses and utilities for computing and displaying
agent performance metrics.
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class EpisodeResult:
    """
    Result of a single episode (puzzle attempt).
    
    Attributes:
        success: Whether the puzzle was solved (all 4 categories found)
        num_guesses: Total number of guesses made
        num_correct: Number of correct guesses (0-4)
        num_mistakes: Number of wrong guesses (0-4)
        total_reward: Cumulative reward
        time_seconds: Wall-clock time for the episode
        puzzle_id: Optional ID of the puzzle
    """
    success: bool
    num_guesses: int
    num_correct: int
    num_mistakes: int
    total_reward: float
    time_seconds: float = 0.0
    puzzle_id: Optional[str] = None
    
    def __repr__(self) -> str:
        status = "✓" if self.success else "✗"
        return (
            f"EpisodeResult({status}, "
            f"guesses={self.num_guesses}, "
            f"correct={self.num_correct}, "
            f"mistakes={self.num_mistakes}, "
            f"reward={self.total_reward:.1f})"
        )


def compute_metrics(results: List[EpisodeResult]) -> dict:
    """
    Compute aggregate metrics from episode results.
    
    Args:
        results: List of EpisodeResult objects
        
    Returns:
        Dictionary of metrics
    """
    if not results:
        return {
            "n_episodes": 0,
            "success_rate": 0.0,
            "avg_guesses": 0.0,
            "avg_correct": 0.0,
            "avg_mistakes": 0.0,
            "avg_reward": 0.0,
            "avg_time": 0.0,
        }
    
    n = len(results)
    
    return {
        "n_episodes": n,
        "success_rate": sum(r.success for r in results) / n,
        "avg_guesses": np.mean([r.num_guesses for r in results]),
        "avg_correct": np.mean([r.num_correct for r in results]),
        "avg_mistakes": np.mean([r.num_mistakes for r in results]),
        "avg_reward": np.mean([r.total_reward for r in results]),
        "avg_time": np.mean([r.time_seconds for r in results]),
        "std_reward": np.std([r.total_reward for r in results]),
        "min_reward": min(r.total_reward for r in results),
        "max_reward": max(r.total_reward for r in results),
    }


def print_metrics(metrics: dict, agent_name: str = "Agent") -> None:
    """
    Print metrics in a formatted table.
    
    Args:
        metrics: Dictionary of metrics from compute_metrics
        agent_name: Name of the agent for display
    """
    print(f"\n{'='*60}")
    print(f"  {agent_name} Results")
    print(f"{'='*60}")
    print(f"  Episodes:      {metrics['n_episodes']}")
    print(f"  Success Rate:  {metrics['success_rate']*100:.1f}%")
    print(f"  Avg Guesses:   {metrics['avg_guesses']:.2f}")
    print(f"  Avg Correct:   {metrics['avg_correct']:.2f}")
    print(f"  Avg Mistakes:  {metrics['avg_mistakes']:.2f}")
    print(f"  Avg Reward:    {metrics['avg_reward']:.2f} (±{metrics.get('std_reward', 0):.2f})")
    print(f"  Avg Time:      {metrics['avg_time']:.3f}s")
    print(f"{'='*60}\n")


def compute_comparison_table(all_metrics: dict) -> str:
    """
    Create a comparison table for multiple agents.
    
    Args:
        all_metrics: Dictionary mapping agent names to their metrics
        
    Returns:
        Formatted table string
    """
    headers = ["Agent", "Success%", "Avg Guess", "Avg Corr", "Avg Mist", "Avg Rew", "Time(s)"]
    col_widths = [20, 10, 10, 10, 10, 10, 10]
    
    lines = []
    
    # Header
    header_line = " | ".join(h.center(w) for h, w in zip(headers, col_widths))
    lines.append(header_line)
    lines.append("-" * len(header_line))
    
    # Data rows
    for agent_name, metrics in all_metrics.items():
        row = [
            agent_name[:col_widths[0]],
            f"{metrics['success_rate']*100:.1f}%",
            f"{metrics['avg_guesses']:.2f}",
            f"{metrics['avg_correct']:.2f}",
            f"{metrics['avg_mistakes']:.2f}",
            f"{metrics['avg_reward']:.2f}",
            f"{metrics['avg_time']:.3f}",
        ]
        row_line = " | ".join(v.center(w) for v, w in zip(row, col_widths))
        lines.append(row_line)
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Example usage
    results = [
        EpisodeResult(success=True, num_guesses=5, num_correct=4, num_mistakes=1, total_reward=14.0),
        EpisodeResult(success=False, num_guesses=6, num_correct=2, num_mistakes=4, total_reward=-8.0),
        EpisodeResult(success=True, num_guesses=4, num_correct=4, num_mistakes=0, total_reward=14.0),
    ]
    
    metrics = compute_metrics(results)
    print_metrics(metrics, "TestAgent")

