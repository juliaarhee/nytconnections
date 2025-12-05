# 🚀 Quick Start - 3 Commands to Test Everything

## 1️⃣ Watch Greedy Agent (Fastest Demo)

```bash
cd /Users/juliarhee/Documents/nytconnections
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 0
```

**What to do:** Press Enter after each guess to continue.

**What you'll see:** Agent uses SBERT to find similar words. Usually gets colors, animals, fruits correct!

---

## 2️⃣ Watch MCTS Agent (Smarter but Slower)

```bash
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 50 --puzzle 0
```

**What to do:** Press Enter after each guess. Wait 1-3 seconds for MCTS to think.

**What you'll see:** Agent runs tree search. Sometimes makes better choices than greedy!

---

## 3️⃣ Evaluate Multiple Agents (See Statistics)

```bash
python -m connections_rl.evaluation.evaluate_agents --agents random greedy mcts --num-episodes 5 --mcts-simulations 30
```

**What to do:** Just wait. Takes ~30 seconds.

**What you'll see:** Performance comparison table showing success rates!

---

## 🎯 Test the Key Insight: Frozen SBERT Cannot Learn

Run this puzzle twice to see the agent make the **same mistake twice**:

```bash
# First run
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 4

# Second run (immediately after)
python -m connections_rl.cli.play_cli --mode watch --agent greedy --puzzle 4
```

**Expected:** Agent makes identical guesses both times (frozen representation!)

---

## 📋 Troubleshooting

**"No module named connections_rl"**
```bash
cd /Users/juliarhee/Documents/nytconnections
```

**"Want to see full automated demo"**
```bash
python demo_script.py
```

**"Want to play manually"**
```bash
python -m connections_rl.cli.play_cli --mode play --agent greedy
```

---

## 🎓 For CS 238 Report

After running demos, note:

1. **Greedy agent** instantly guesses, good on semantic categories
2. **MCTS agent** takes 1-3 seconds, explores possibilities  
3. **Both use frozen SBERT** → cannot learn wordplay patterns
4. **Agent repeats mistakes** on same puzzle (no learning)

This demonstrates the representation bottleneck in POMDPs! 🚀

