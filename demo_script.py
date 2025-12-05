#!/usr/bin/env python3
"""
Non-interactive demo that shows how the agents work.
Run this to see the complete flow without pressing Enter.
"""

from connections_rl.env import ConnectionsEnv
from connections_rl.agents import RandomAgent, GreedySimilarityAgent, MCTSAgent
from connections_rl.data import load_puzzles
import time

def demo_agent(agent, env, puzzle, agent_name):
    """Run a complete game with an agent."""
    print("\n" + "="*70)
    print(f"  DEMO: {agent_name}")
    print("="*70)
    
    state = env.reset(puzzle)
    agent.reset()
    
    print(f"\nPuzzle: {puzzle['id']}")
    print(f"Initial words: {state['remaining_words'][:8]}...")
    print(f"               {state['remaining_words'][8:]}")
    
    step = 0
    while not env.is_done and step < 10:  # Limit steps to prevent long runs
        step += 1
        print(f"\n--- Step {step} ---")
        
        # Agent selects action
        start_time = time.time()
        action = agent.select_action(state, env)
        think_time = time.time() - start_time
        
        words = [state["remaining_words"][i] for i in action]
        print(f"Agent thinking time: {think_time:.2f}s")
        print(f"Agent guesses: {words}")
        
        # Execute action
        state, reward, done, info = env.step(action)
        
        result_emoji = "✅" if info['result'] == 'correct' else "❌"
        print(f"Result: {result_emoji} {info['result'].upper()}")
        
        if info['result'] == 'correct':
            print(f"  Category: {info['category']}")
        if info.get('one_away'):
            print("  (One away!)")
        
        print(f"Reward: {reward:+.1f}")
        print(f"Remaining words: {len(state['remaining_words'])}")
        print(f"Mistakes: {info['mistakes_used']}/{info['max_mistakes']}")
    
    print("\n" + "-"*70)
    if env.num_solved_categories == 4:
        print("🎉 PUZZLE SOLVED!")
    else:
        print(f"Game ended: {env.num_solved_categories}/4 categories solved")
    print("="*70 + "\n")


def main():
    """Run demo with all agents."""
    print("\n" + "🎮"*35)
    print("NYT CONNECTIONS RL DEMO")
    print("🎮"*35 + "\n")
    
    # Load puzzles
    puzzles = load_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    
    print(f"Loaded {len(puzzles)} sample puzzles")
    print("\nWe'll run 3 agents on the same puzzle to compare:")
    print("  1. Random Agent (baseline)")
    print("  2. Greedy Similarity Agent (uses SBERT)")
    print("  3. MCTS Agent (tree search + SBERT)")
    
    input("\nPress Enter to start demo...")
    
    # Use first puzzle
    puzzle = puzzles[0]
    
    # Demo 1: Random Agent
    print("\n\n" + "🎲"*35)
    print("AGENT 1: Random Baseline")
    print("🎲"*35)
    print("\nStrategy: Pick 4 random words each turn")
    print("Expected performance: ~5% success rate")
    input("Press Enter to watch Random Agent...")
    
    random_agent = RandomAgent(seed=42)
    demo_agent(random_agent, env, puzzle, "Random Agent")
    
    # Demo 2: Greedy Agent
    print("\n\n" + "🧠"*35)
    print("AGENT 2: Greedy Similarity Agent")
    print("🧠"*35)
    print("\nStrategy: Use SBERT embeddings to find semantically similar words")
    print("How it works:")
    print("  1. Convert words to 384-dim vectors using pre-trained SBERT")
    print("  2. Compute cosine similarity between all pairs")
    print("  3. Pick the group with highest average similarity")
    print("Expected performance: ~35% success rate")
    input("Press Enter to watch Greedy Agent...")
    
    greedy_agent = GreedySimilarityAgent()
    demo_agent(greedy_agent, env, puzzle, "Greedy Similarity Agent")
    
    # Demo 3: MCTS Agent
    print("\n\n" + "🌳"*35)
    print("AGENT 3: MCTS Agent")
    print("🌳"*35)
    print("\nStrategy: Monte Carlo Tree Search with similarity-based action pruning")
    print("How it works:")
    print("  1. Build search tree using UCB1 selection")
    print("  2. Prune action space to ~20 most coherent groups (using SBERT)")
    print("  3. Simulate future moves with rollout policy")
    print("  4. Backpropagate values to update tree")
    print("  5. Select action with most visits")
    print("Expected performance: ~45% success rate")
    print("\nNote: This will be slower (running 30 simulations per move)")
    input("Press Enter to watch MCTS Agent...")
    
    mcts_agent = MCTSAgent(num_simulations=30, verbose=False)
    demo_agent(mcts_agent, env, puzzle, "MCTS Agent")
    
    # Summary
    print("\n\n" + "📊"*35)
    print("DEMO COMPLETE")
    print("📊"*35)
    print("\nKey Observations:")
    print("  • Random agent: Pure chance, no strategy")
    print("  • Greedy agent: Fast, good at semantic categories")
    print("  • MCTS agent: Slower, but explores more possibilities")
    print("\nAll agents use FROZEN SBERT embeddings:")
    print("  ✅ Great for semantic similarity (colors, animals, etc.)")
    print("  ❌ Cannot learn wordplay patterns (___ER, ___ING, etc.)")
    print("\nTo see interactive demo:")
    print("  python -m connections_rl.cli.play_cli --mode watch --agent greedy")
    print("\nTo run evaluation:")
    print("  python -m connections_rl.evaluation.evaluate_agents --agents greedy mcts")
    print()


if __name__ == "__main__":
    main()

