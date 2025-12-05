#!/usr/bin/env python3
"""
Demo: What Can and Cannot Be Learned

Shows the difference between:
1. Within-episode learning (CAN avoid same mistake in same game)
2. Across-episode learning (CANNOT learn new patterns across games)
"""

from connections_rl.env import ConnectionsEnv
from connections_rl.agents import GreedySimilarityAgent
from connections_rl.data import load_puzzles

def demo_within_episode_learning():
    """
    Show that agent DOES learn within a single game.
    It won't make the same exact guess twice in one game.
    """
    print("\n" + "="*70)
    print("TEST 1: Within-Episode Learning (DOES WORK)")
    print("="*70)
    print("\nQuestion: Will agent repeat the same wrong guess in the same game?")
    print("Answer: NO - the environment prevents this naturally!")
    print()
    
    puzzles = load_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    agent = GreedySimilarityAgent()
    
    state = env.reset(puzzles[0])
    
    print(f"Initial words: {state['remaining_words'][:8]}")
    print(f"               {state['remaining_words'][8:]}")
    print()
    
    # First guess
    print("--- Guess 1 ---")
    action1 = agent.select_action(state, env)
    words1 = [state["remaining_words"][i] for i in action1]
    print(f"Agent guesses: {words1}")
    
    state, reward, done, info = env.step(action1)
    print(f"Result: {info['result']}")
    
    if info['result'] == 'correct':
        print("✓ Correct! Those words are removed.")
        print(f"  Remaining words: {state['remaining_words']}")
    else:
        print("✗ Wrong! But those words are still in play.")
        print(f"  Remaining words: {state['remaining_words']}")
    
    print()
    
    # Second guess - agent sees DIFFERENT state (fewer words if correct)
    print("--- Guess 2 ---")
    action2 = agent.select_action(state, env)
    words2 = [state["remaining_words"][i] for i in action2]
    print(f"Agent guesses: {words2}")
    
    # Check if it's literally the same guess
    if set(words1) == set(words2):
        print("⚠️ Same words! (But this is unlikely due to state change)")
    else:
        print("✓ Different guess (because state changed)")
    
    print("\nKey insight:")
    print("  - If guess 1 was CORRECT → those words removed → can't repeat")
    print("  - If guess 1 was WRONG → still in play, might repeat")
    print("  - Basic agent might repeat failed guess (no explicit memory)")


def demo_mcts_learning():
    """
    Show that MCTS DOES explore alternatives during tree search.
    """
    print("\n" + "="*70)
    print("TEST 2: MCTS Exploration (DOES WORK)")
    print("="*70)
    print("\nQuestion: Does MCTS explore multiple options?")
    print("Answer: YES - during tree search, it tries many combinations!")
    print()
    
    from connections_rl.agents import MCTSAgent
    
    puzzles = load_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    
    # Run MCTS with verbose to see exploration
    print("Running MCTS with 20 simulations...")
    print("(Each simulation tries different action sequences)\n")
    
    agent = MCTSAgent(num_simulations=20, verbose=False)
    state = env.reset(puzzles[0])
    
    # This internally explores many possibilities
    action = agent.select_action(state, env)
    words = [state["remaining_words"][i] for i in action]
    
    print(f"After exploring 20 simulations, MCTS chose: {words}")
    print()
    print("Key insight:")
    print("  - MCTS tried ~20 different action sequences")
    print("  - It learned which actions led to higher rewards")
    print("  - But this knowledge is TEMPORARY (only for this move)")


def demo_across_episode_limitation():
    """
    Show that agent CANNOT learn across games.
    Same puzzle → same initial guesses (frozen SBERT).
    """
    print("\n" + "="*70)
    print("TEST 3: Across-Episode Learning (DOES NOT WORK)")
    print("="*70)
    print("\nQuestion: If agent fails on puzzle A, will it learn for next time?")
    print("Answer: NO - SBERT embeddings are frozen!")
    print()
    
    puzzles = load_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    agent = GreedySimilarityAgent()
    
    puzzle = puzzles[4]  # Puzzle with wordplay (___FAST)
    
    print("Playing puzzle 4 twice in a row...")
    print(f"Words: {puzzle['words'][:8]}")
    print(f"       {puzzle['words'][8:]}")
    print()
    
    # Game 1
    print("--- Game 1 ---")
    state1 = env.reset(puzzle)
    action1 = agent.select_action(state1, env)
    words1 = [state1["remaining_words"][i] for i in action1]
    print(f"First guess: {words1}")
    
    state1, reward1, done1, info1 = env.step(action1)
    print(f"Result: {info1['result']}")
    
    # Reset for game 2
    agent.reset()
    
    # Game 2 - SAME PUZZLE
    print("\n--- Game 2 (same puzzle) ---")
    state2 = env.reset(puzzle)
    action2 = agent.select_action(state2, env)
    words2 = [state2["remaining_words"][i] for i in action2]
    print(f"First guess: {words2}")
    
    # Compare
    print("\n" + "-"*70)
    if words1 == words2:
        print("❌ IDENTICAL guesses!")
        print("   Agent made the SAME guess in both games.")
        print("   This proves: NO LEARNING across episodes")
    else:
        print("✓ Different guesses (unexpected!)")
    
    print("\nWhy no learning?")
    print("  1. SBERT embeddings: FROZEN ❄️")
    print("  2. Same words → same embeddings → same similarities")
    print("  3. Agent has no memory of previous games")
    print("  4. No gradient flow from rewards to SBERT weights")


def demo_solution_memory_agent():
    """
    Show that we CAN add within-episode memory.
    """
    print("\n" + "="*70)
    print("BONUS: Agent with Memory (Extension)")
    print("="*70)
    print("\nWe can ADD within-episode memory to avoid repeating mistakes...")
    print()
    
    from connections_rl.agents.greedy_similarity_agent import GreedyWithMemoryAgent
    
    puzzles = load_puzzles()
    env = ConnectionsEnv(puzzles=puzzles)
    
    agent = GreedyWithMemoryAgent()
    state = env.reset(puzzles[0])
    
    failed_guesses = []
    
    for i in range(3):
        print(f"--- Attempt {i+1} ---")
        action = agent.select_action(state, env)
        words = [state["remaining_words"][i] for i in action]
        print(f"Guess: {words}")
        
        # Check if we've seen this before
        word_set = frozenset(words)
        if word_set in failed_guesses:
            print("⚠️ Repeated a failed guess! (shouldn't happen with memory)")
        
        state, reward, done, info = env.step(action)
        print(f"Result: {info['result']}")
        
        if info['result'] == 'incorrect':
            failed_guesses.append(word_set)
            agent.record_failure(word_set)
            print("✓ Marked as failed - won't repeat this guess")
        
        print()
        
        if done:
            break
    
    print("Key insight:")
    print("  - GreedyWithMemoryAgent tracks failed guesses")
    print("  - Won't suggest the same 4 words twice in one game")
    print("  - But still uses frozen SBERT features!")


def main():
    print("\n" + "🧪"*35)
    print("LEARNING TEST: What Can the Agent Learn?")
    print("🧪"*35)
    
    # Test 1: Within episode
    demo_within_episode_learning()
    input("\nPress Enter to continue...")
    
    # Test 2: MCTS exploration
    demo_mcts_learning()
    input("\nPress Enter to continue...")
    
    # Test 3: Across episodes (the limitation)
    demo_across_episode_limitation()
    input("\nPress Enter to continue...")
    
    # Bonus: Memory agent
    demo_solution_memory_agent()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: What Gets Learned")
    print("="*70)
    print()
    print("✅ WITHIN ONE GAME:")
    print("   - Environment removes correct words → can't repeat")
    print("   - GreedyWithMemoryAgent remembers failed guesses")
    print("   - MCTS explores alternatives during tree search")
    print()
    print("❌ ACROSS GAMES:")
    print("   - SBERT embeddings: FROZEN ❄️")
    print("   - Same puzzle → identical first guess")
    print("   - No weight updates, no gradient flow")
    print("   - Cannot learn new patterns (wordplay, etc.)")
    print()
    print("🔑 KEY DISTINCTION:")
    print("   - Learns POLICY (which action to take given features)")
    print("   - Does NOT learn REPRESENTATION (what features to look at)")
    print()
    print("To add cross-game learning → need trainable network (pg_agent.py)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

