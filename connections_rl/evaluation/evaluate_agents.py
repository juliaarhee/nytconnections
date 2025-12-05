"""
Agent evaluation script.

Provides functions to evaluate agents on puzzle sets and compare performance.
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Type

from tqdm import tqdm

from connections_rl.env import ConnectionsEnv
from connections_rl.agents import BaseAgent, RandomAgent, GreedySimilarityAgent, MCTSAgent
from connections_rl.data import load_puzzles
from connections_rl.config import EVAL_NUM_EPISODES, RANDOM_SEED
from .metrics import EpisodeResult, compute_metrics, print_metrics, compute_comparison_table


def evaluate_agent(
    agent: BaseAgent,
    env: ConnectionsEnv,
    puzzles: Optional[List[dict]] = None,
    num_episodes: int = EVAL_NUM_EPISODES,
    verbose: bool = False,
) -> List[EpisodeResult]:
    """
    Evaluate an agent on a set of puzzles.
    
    Args:
        agent: The agent to evaluate
        env: Environment instance
        puzzles: List of puzzles to use. If None, uses all available.
        num_episodes: Maximum number of episodes to run
        verbose: Print progress information
        
    Returns:
        List of EpisodeResult objects
    """
    if puzzles is None:
        puzzles = env.puzzles
    
    # Limit to num_episodes
    puzzles_to_use = puzzles[:num_episodes]
    
    results = []
    
    iterator = puzzles_to_use
    if verbose:
        iterator = tqdm(iterator, desc=f"Evaluating {agent.name}")
    
    for puzzle in iterator:
        result = run_episode(agent, env, puzzle)
        results.append(result)
    
    return results


def run_episode(
    agent: BaseAgent,
    env: ConnectionsEnv,
    puzzle: dict,
) -> EpisodeResult:
    """
    Run a single episode and return the result.
    
    Args:
        agent: The agent to run
        env: Environment instance
        puzzle: The puzzle to solve
        
    Returns:
        EpisodeResult for this episode
    """
    start_time = time.time()
    
    state = env.reset(puzzle)
    agent.reset()
    
    total_reward = 0.0
    num_guesses = 0
    
    while not env.is_done:
        try:
            action = agent.select_action(state, env)
            state, reward, done, info = env.step(action)
            total_reward += reward
            num_guesses += 1
        except Exception as e:
            print(f"Error during episode: {e}")
            break
    
    elapsed_time = time.time() - start_time
    
    return EpisodeResult(
        success=env.num_solved_categories == 4,
        num_guesses=num_guesses,
        num_correct=env.num_solved_categories,
        num_mistakes=env._mistakes_used,
        total_reward=total_reward,
        time_seconds=elapsed_time,
        puzzle_id=puzzle.get("id"),
    )


def compare_agents(
    agents: List[BaseAgent],
    env: ConnectionsEnv,
    puzzles: Optional[List[dict]] = None,
    num_episodes: int = EVAL_NUM_EPISODES,
    verbose: bool = True,
) -> dict:
    """
    Compare multiple agents on the same puzzle set.
    
    Args:
        agents: List of agents to compare
        env: Environment instance
        puzzles: List of puzzles (uses same puzzles for all agents)
        num_episodes: Number of episodes per agent
        verbose: Print progress and results
        
    Returns:
        Dictionary mapping agent names to their metrics
    """
    if puzzles is None:
        puzzles = env.puzzles
    
    puzzles_to_use = puzzles[:num_episodes]
    all_metrics = {}
    
    for agent in agents:
        if verbose:
            print(f"\nEvaluating {agent.name}...")
        
        results = evaluate_agent(
            agent, env, puzzles_to_use,
            num_episodes=num_episodes,
            verbose=verbose
        )
        
        metrics = compute_metrics(results)
        all_metrics[agent.name] = metrics
        
        if verbose:
            print_metrics(metrics, agent.name)
    
    if verbose and len(agents) > 1:
        print("\n" + "="*80)
        print("  COMPARISON TABLE")
        print("="*80)
        print(compute_comparison_table(all_metrics))
        print("="*80 + "\n")
    
    return all_metrics


def get_agent_by_name(name: str, **kwargs) -> BaseAgent:
    """
    Create an agent by name.
    
    Args:
        name: Agent name ('random', 'greedy', 'mcts')
        **kwargs: Additional agent parameters
        
    Returns:
        Agent instance
    """
    name = name.lower()
    
    if name == "random":
        return RandomAgent(seed=RANDOM_SEED)
    elif name == "greedy":
        return GreedySimilarityAgent(**kwargs)
    elif name == "mcts":
        return MCTSAgent(**kwargs)
    else:
        raise ValueError(f"Unknown agent: {name}")


def main():
    """Main entry point for evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate Connections agents")
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["random", "greedy", "mcts"],
        help="Agents to evaluate (random, greedy, mcts)"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=EVAL_NUM_EPISODES,
        help="Number of episodes to run"
    )
    parser.add_argument(
        "--mcts-simulations",
        type=int,
        default=50,
        help="Number of MCTS simulations per move"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results (JSON)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed progress"
    )
    
    args = parser.parse_args()
    
    # Load puzzles and create environment
    puzzles = load_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    
    print(f"Loaded {len(puzzles)} puzzles")
    print(f"Evaluating agents: {args.agents}")
    print(f"Episodes per agent: {args.num_episodes}")
    
    # Create agents
    agents = []
    for agent_name in args.agents:
        if agent_name == "mcts":
            agent = get_agent_by_name(agent_name, num_simulations=args.mcts_simulations)
        else:
            agent = get_agent_by_name(agent_name)
        agents.append(agent)
    
    # Run comparison
    all_metrics = compare_agents(
        agents, env,
        num_episodes=args.num_episodes,
        verbose=args.verbose
    )
    
    # Save results if requested
    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()

