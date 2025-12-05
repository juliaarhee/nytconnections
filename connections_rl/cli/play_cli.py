"""
Interactive CLI for playing and demonstrating Connections.

Allows users to:
- Watch agents play puzzles
- Play manually with agent suggestions
- Run quick evaluations
"""

import argparse
import sys
from typing import Optional

from connections_rl.env import ConnectionsEnv
from connections_rl.agents import RandomAgent, GreedySimilarityAgent, MCTSAgent
from connections_rl.data import load_puzzles, create_sample_puzzles
from connections_rl.config import RANDOM_SEED


def get_agent(name: str, **kwargs):
    """Create agent by name."""
    name = name.lower()
    if name == "random":
        return RandomAgent(seed=RANDOM_SEED)
    elif name == "greedy":
        return GreedySimilarityAgent()
    elif name == "mcts":
        num_sims = kwargs.get("mcts_simulations", 50)
        return MCTSAgent(num_simulations=num_sims, verbose=True)
    else:
        raise ValueError(f"Unknown agent: {name}")


def watch_agent_play(env: ConnectionsEnv, agent, puzzle: Optional[dict] = None):
    """Watch an agent play a puzzle."""
    state = env.reset(puzzle)
    agent.reset()
    
    print("\n" + "="*60)
    print(f"  Agent: {agent.name}")
    print("="*60)
    env.render()
    
    step = 0
    while not env.is_done:
        step += 1
        print(f"\n--- Step {step} ---")
        print("Agent is thinking...")
        
        action = agent.select_action(state, env)
        words = [state["remaining_words"][i] for i in action]
        print(f"Agent guesses: {words}")
        
        input("Press Enter to submit...")
        
        state, reward, done, info = env.step(action)
        
        # Record failures for agents with memory
        if info['result'] == 'incorrect' and hasattr(agent, 'record_failure'):
            agent.record_failure(info['words'])
        
        print(f"Result: {info['result'].upper()}")
        if info.get("one_away"):
            print("  (One away!)")
        print(f"Reward: {reward:+.1f}")
        
        env.render()
    
    print("\n" + "="*60)
    if env.num_solved_categories == 4:
        print("  🎉 PUZZLE SOLVED!")
    else:
        print("  💀 GAME OVER")
    print("="*60 + "\n")


def play_with_suggestions(env: ConnectionsEnv, agent, puzzle: Optional[dict] = None):
    """Play manually with agent suggestions."""
    state = env.reset(puzzle)
    agent.reset()
    
    print("\n" + "="*60)
    print("  Manual Play with Agent Suggestions")
    print("="*60)
    env.render()
    
    while not env.is_done:
        words = state["remaining_words"]
        
        # Get agent suggestion
        print("\nAgent is thinking...")
        suggestion = agent.select_action(state, env)
        suggested_words = [words[i] for i in suggestion]
        print(f"Agent suggests: {suggested_words}")
        
        # Get user input
        print("\nEnter 4 numbers (e.g., '0 1 2 3') or 'a' to accept suggestion:")
        user_input = input("> ").strip()
        
        if user_input.lower() == 'a':
            action = suggestion
        elif user_input.lower() == 'q':
            print("Quitting...")
            return
        else:
            try:
                indices = [int(x) for x in user_input.split()]
                if len(indices) != 4:
                    print("Please enter exactly 4 numbers")
                    continue
                action = tuple(indices)
            except ValueError:
                print("Invalid input. Enter 4 numbers or 'a'")
                continue
        
        state, reward, done, info = env.step(action)
        
        # Record failures for agents with memory
        if info['result'] == 'incorrect' and hasattr(agent, 'record_failure'):
            agent.record_failure(info['words'])
        
        print(f"\nResult: {info['result'].upper()}")
        if info.get("one_away"):
            print("  (One away!)")
        
        env.render()
    
    print("\n" + "="*60)
    if env.num_solved_categories == 4:
        print("  🎉 PUZZLE SOLVED!")
    else:
        print("  💀 GAME OVER")
    print("="*60 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="NYT Connections Solver CLI")
    parser.add_argument(
        "--mode",
        choices=["watch", "play", "eval"],
        default="watch",
        help="Mode: watch agent, play with suggestions, or evaluate"
    )
    parser.add_argument(
        "--agent",
        choices=["random", "greedy", "mcts"],
        default="greedy",
        help="Agent to use"
    )
    parser.add_argument(
        "--puzzle",
        type=int,
        default=0,
        help="Puzzle index to use"
    )
    parser.add_argument(
        "--mcts-sims",
        type=int,
        default=50,
        help="MCTS simulations per move"
    )
    
    args = parser.parse_args()
    
    # Load puzzles
    try:
        puzzles = load_puzzles()
    except Exception:
        print("Creating sample puzzles...")
        puzzles = create_sample_puzzles()
    
    if args.puzzle >= len(puzzles):
        print(f"Puzzle {args.puzzle} not found. Using puzzle 0.")
        args.puzzle = 0
    
    env = ConnectionsEnv(puzzles=puzzles)
    agent = get_agent(args.agent, mcts_simulations=args.mcts_sims)
    puzzle = puzzles[args.puzzle]
    
    print(f"\nNYT Connections Solver")
    print(f"Mode: {args.mode}")
    print(f"Agent: {agent.name}")
    print(f"Puzzle: {puzzle.get('id', args.puzzle)}")
    
    if args.mode == "watch":
        watch_agent_play(env, agent, puzzle)
    elif args.mode == "play":
        play_with_suggestions(env, agent, puzzle)
    else:
        from connections_rl.evaluation import evaluate_agent, compute_metrics, print_metrics
        results = evaluate_agent(agent, env, puzzles[:10], verbose=True)
        metrics = compute_metrics(results)
        print_metrics(metrics, agent.name)


if __name__ == "__main__":
    main()

