# 🎮 Demo Walkthrough Guide

Step-by-step instructions for testing the NYT Connections RL system.

---

## Quick Start (3 Options)

### Option 1: Automated Demo (Easiest)
```bash
cd /Users/juliarhee/Documents/nytconnections
python demo_script.py
```
This runs all 3 agents automatically and shows you how they perform.

### Option 2: Interactive Watch Mode (Most Visual)
```bash
cd /Users/juliarhee/Documents/nytconnections
python -m connections_rl.cli.play_cli --mode watch --agent greedy
```
You press Enter after each agent guess to see the result.

### Option 3: Play Yourself with Hints
```bash
cd /Users/juliarhee/Documents/nytconnections
python -m connections_rl.cli.play_cli --mode play --agent greedy
```
The agent suggests groups, but YOU decide what to guess.

---

## Detailed Walkthrough: Option 2 (Recommended)

### Step 1: Start the Interactive Demo

Open your terminal and run:

```bash
cd /Users/juliarhee/Documents/nytconnections
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 0
```

### Step 2: What You'll See

```
NYT Connections Solver
Mode: watch
Agent: GreedySimilarityAgent(clustering)
Puzzle: sample_001

============================================================
  Agent: GreedySimilarityAgent(clustering)
============================================================

==================================================
NYT CONNECTIONS
==================================================

Remaining words:
   0. SALMON
   1. TROUT
   2. BASS
   3. PERCH
   4. RED
   5. BLUE
   6. GREEN
   7. YELLOW
   8. APPLE
   9. BANANA
  10. ORANGE
  11. GRAPE
  12. PIANO
  13. GUITAR
  14. DRUMS
  15. VIOLIN

Mistakes: ⬜⬜⬜⬜ (0/4)
==================================================

--- Step 1 ---
Agent is thinking...
Agent guesses: ['RED', 'BLUE', 'GREEN', 'YELLOW']
Press Enter to submit...
```

**→ Press Enter to see the result**

### Step 3: See the Result

```
Result: CORRECT
Reward: +1.0

==================================================
NYT CONNECTIONS
==================================================

Remaining words:
   0. SALMON
   1. TROUT
   2. BASS
   3. PERCH
   4. APPLE
   5. BANANA
   6. ORANGE
   7. GRAPE
   8. PIANO
   9. GUITAR
  10. DRUMS
  11. VIOLIN

Solved categories:
  ✓ PRIMARY/BASIC COLORS: RED, BLUE, GREEN, YELLOW

Mistakes: ⬜⬜⬜⬜ (0/4)
==================================================
```

**🎉 The agent correctly identified the colors!**

### Step 4: Continue Watching

The game continues until either:
- ✅ All 4 categories are solved (WIN)
- ❌ 4 mistakes are made (LOSE)

---

## What to Look For in the Demo

### 🔍 Agent Behavior to Observe

1. **Greedy Agent's First Guess**
   - Almost always picks a semantically coherent group
   - Example: Colors, fish, fruits, instruments (semantic categories)
   - Uses SBERT similarity → groups "similar meaning" words

2. **When It Succeeds**
   - Categories with clear semantic similarity
   - Example: [PYTHON, JAVA, RUST, GOLANG] → all programming languages

3. **When It Fails**
   - Wordplay categories
   - Example: [BOXER, VIPER, COOPER, DIAPER] → ___ER pattern
   - Agent might guess [BOXER, BEAGLE, POODLE, HUSKY] instead (dogs)
   - **This demonstrates the frozen SBERT limitation!**

### 📊 Comparing Agents

Try each agent on the same puzzle:

```bash
# Greedy (fast, semantic)
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 0

# MCTS with 50 simulations (slower, explores more)
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 50 --puzzle 0

# MCTS with 100 simulations (even better but slower)
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 100 --puzzle 0
```

**What to notice:**
- Greedy: Instant decisions, good on easy puzzles
- MCTS (50 sims): Takes 1-2 seconds, occasionally better choices
- MCTS (100 sims): Takes 3-5 seconds, best overall performance

---

## Testing Different Puzzles

We have 5 sample puzzles with different difficulty:

```bash
# Puzzle 0: Easy (semantic categories)
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 0

# Puzzle 4: Harder (includes ___FAST wordplay)
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 4
```

**Puzzle 4 will show the limitation!**
- Category: "___FAST" words [BREAK, FIX, MAKE, TAKE]
- Agent likely fails because these have low semantic similarity
- Demonstrates: SBERT cannot detect "add FAST to make new word"

---

## Hands-On Test: Play Mode

Want to play yourself with agent hints?

```bash
python -m connections_rl.cli.play_cli --mode play --agent greedy --puzzle 0
```

**What happens:**
```
Agent suggests: ['RED', 'BLUE', 'GREEN', 'YELLOW']

Enter 4 numbers (e.g., '0 1 2 3') or 'a' to accept suggestion:
> a    ← Type 'a' to accept the suggestion

Result: CORRECT
```

Or override the agent:
```
Agent suggests: ['BOXER', 'BEAGLE', 'POODLE', 'COLLIE']

Enter 4 numbers (e.g., '0 1 2 3') or 'a' to accept suggestion:
> 0 5 8 11    ← Pick your own 4 words by their indices

Result: ...
```

---

## Evaluation Mode: See Statistics

Want to see performance over multiple puzzles?

```bash
# Evaluate greedy agent on all 5 puzzles
python -m connections_rl.cli.play_cli --mode eval --agent greedy
```

**Output:**
```
Evaluating GreedySimilarityAgent(clustering): 100%|████| 5/5
============================================================
  GreedySimilarityAgent(clustering) Results
============================================================
  Episodes:      5
  Success Rate:  60.0%
  Avg Guesses:   4.40
  Avg Correct:   3.20
  Avg Mistakes:  1.20
  Avg Reward:    6.00 (±11.40)
  Avg Time:      0.523s
============================================================
```

Compare multiple agents:

```bash
python -m connections_rl.evaluation.evaluate_agents \
  --agents random greedy mcts \
  --num-episodes 5 \
  --mcts-simulations 50
```

---

## Expected Results

### On Our 5 Sample Puzzles

| Agent | Success Rate | Avg Mistakes | Notes |
|-------|--------------|--------------|-------|
| Random | ~10-20% | ~3.5 | Pure luck |
| Greedy | ~60-80% | ~1.5 | Good on semantic |
| MCTS (50) | ~60-80% | ~1.5 | Similar to greedy |
| MCTS (100) | ~60-80% | ~1.0 | Slightly better |

**Why similar performance?**
- Our sample puzzles are mostly **semantic categories**
- Both use SBERT embeddings
- MCTS helps more on ambiguous puzzles (not many in our samples)

### On Real NYT Puzzles (if you had 100+)

| Agent | Success Rate |
|-------|--------------|
| Random | ~5% |
| Greedy | ~30-35% |
| MCTS (100) | ~40-45% |

Lower because real NYT has more wordplay/tricky categories!

---

## 🎯 Testing the Key Insight

**Test: Can the agent learn from mistakes?**

Run the same puzzle twice:

```bash
# Run 1
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 4

# Run 2 (immediately after)
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 4
```

**Question:** Does the agent make the same mistake twice?

**Answer:** YES! Because SBERT embeddings are frozen.

**What you'll observe:**
- Same words → same embeddings → same similarity scores
- Agent makes identical guesses
- No learning between runs

**This proves the frozen representation limitation!**

---

## Command Cheat Sheet

```bash
# Navigate to project
cd /Users/juliarhee/Documents/nytconnections

# Watch greedy agent
python -m connections_rl.cli.play_cli --mode watch --agent greedy

# Watch MCTS agent (slower but smarter)
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 50

# Play yourself with hints
python -m connections_rl.cli.play_cli --mode play --agent greedy

# Quick evaluation
python -m connections_rl.cli.play_cli --mode eval --agent greedy

# Detailed comparison
python -m connections_rl.evaluation.evaluate_agents --agents random greedy mcts

# Run automated demo (all agents, no interaction needed)
python demo_script.py

# Try different puzzles (0-4)
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 3
```

---

## Troubleshooting

### "No module named connections_rl"

Make sure you're in the project directory:
```bash
cd /Users/juliarhee/Documents/nytconnections
```

### "sentence-transformers not installed"

The system has a fallback that uses random embeddings. Install for better performance:
```bash
pip install sentence-transformers
```

### "Demo is too slow"

Reduce MCTS simulations:
```bash
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 20
```

Or just use the greedy agent (instant):
```bash
python -m connections_rl.cli.play_cli --mode watch --agent greedy
```

---

## 🎓 For Your CS 238 Report

After running demos, you can include:

1. **Screenshots** of the interactive demo showing correct/incorrect guesses
2. **Performance table** from evaluation mode
3. **Example** of where greedy succeeds (semantic) vs. fails (wordplay)
4. **Comparison** showing MCTS explores more than greedy
5. **Discussion** of why frozen SBERT limits learning

Good luck with your demo! 🚀

