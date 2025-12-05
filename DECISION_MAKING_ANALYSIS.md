# Agent Decision-Making Analysis: Steps 3 & 4

## 🔍 What Actually Happened

### Step 3: "One Away" Failure
```
Remaining: [ROCK, PAPER, SCISSORS, LIZARD, SWIFT, SPARROW, ROBIN, FINCH]

Agent process:
1. Compute SBERT embeddings (384 dimensions per word)
2. Calculate similarity matrix (8×8)
3. Generate candidate groups using seed expansion:
   - For each word, find 3 most similar neighbors
   
Top candidates by coherence score:
  1. [LIZARD, SPARROW, ROBIN, FINCH] → 0.464 ← HIGHEST
  2. [SWIFT, SPARROW, ROBIN, FINCH]  → 0.458
  3. [LIZARD, SWIFT, ROBIN, FINCH]   → 0.344
  
Agent picks #1 (highest similarity)
→ Guesses: [LIZARD, SPARROW, ROBIN, FINCH]
→ Result: ❌ WRONG (but "one away"!)
→ Reward: -0.25 (with shaped rewards)
→ Memory: Add to failed_guesses set
```

**Why this group?**
- SPARROW ↔ ROBIN: 0.66 similarity (very high!)
- SPARROW ↔ FINCH: 0.67 similarity (very high!)
- ROBIN ↔ FINCH: 0.58 similarity (high)
- LIZARD appears somewhat similar to birds (0.35-0.37)
- Average coherence: 0.464 (best available)

### Step 4: Learning from Failure
```
Remaining: [ROCK, PAPER, SCISSORS, LIZARD, SWIFT, SPARROW, ROBIN, FINCH]
           (SAME 8 words!)

Agent process:
1. Compute embeddings (SAME as Step 3)
2. Calculate similarity matrix (SAME)
3. Generate candidates (SAME)
4. BUT NOW: Check failed_guesses memory
   
Top candidates:
  1. [LIZARD, SPARROW, ROBIN, FINCH] → 0.464 ❌ IN MEMORY - SKIP!
  2. [SWIFT, SPARROW, ROBIN, FINCH]  → 0.458 ✅ Not in memory - TRY!
  
Agent picks #2 (highest AVAILABLE)
→ Guesses: [SWIFT, SPARROW, ROBIN, FINCH]
→ Result: ✅ CORRECT!
→ Reward: +1.0
```

**Why this worked?**
- Similarity scores are ALMOST the same (0.464 vs 0.458)
- Only difference: LIZARD → SWIFT swap
- Both have high similarity to other birds
- Memory prevented repeating the LIZARD mistake

---

## 🎯 Key Insight: How Rewards Affect Agents

### For GreedySimilarityAgent (What We Saw):

**Rewards DO NOT directly guide the next choice**

```python
# What GreedySimilarityAgent does:
Step 3:
  1. Compute similarities (based on SBERT)
  2. Pick highest coherence group
  3. Receive reward: -0.25
  4. Store in memory: "This group failed"

Step 4:
  1. Compute SAME similarities
  2. Top group is SAME as Step 3
  3. Check memory: "Already failed!"
  4. Pick NEXT best group
  5. Receive reward: +1.0

# The -0.25 vs -1.0 doesn't affect Step 4's decision!
# Memory avoids repetition, but similarity scores drive selection.
```

**Why?**
- No lookahead: Picks one group, sees result, moves on
- Reward only seen AFTER action (too late to guide choice)
- Memory is binary: "failed" or "not failed"
- Doesn't distinguish -0.25 from -1.0

---

### For MCTSAgent (Would Be Different):

**Rewards DIRECTLY guide the tree search through Q-values**

```python
# What MCTS does with shaped rewards:

MCTS Tree Search (Step 3):

Simulation 1:
  Try [LIZARD, SPARROW, ROBIN, FINCH]
  → One away! Reward: -0.25
  → Update: Q([LIZARD, ...]) = -0.25
  → Think: "Not great, but not terrible"

Simulation 2:
  Try [ROCK, PAPER, SCISSORS, LIZARD]
  → Completely wrong! Reward: -1.0
  → Update: Q([ROCK, ...]) = -1.0
  → Think: "This is MUCH worse"

Simulation 3:
  UCB formula prefers actions with higher Q
  → Q([LIZARD, ...]) = -0.25 is BETTER than -1.0
  → Explore variations of [LIZARD, ...]
  → Try [SWIFT, SPARROW, ROBIN, FINCH]
  → Correct! Reward: +1.0
  → Update: Q([SWIFT, ...]) = +1.0

Final Selection:
  Pick action with highest visits AND Q-value
  → [SWIFT, SPARROW, ROBIN, FINCH] explored more
  → Because -0.25 signaled "you're close!"
```

**Why it matters:**
- MCTS does lookahead (simulates future)
- Q-values distinguish -0.25 from -1.0
- UCB formula: Q(s,a) + c√(ln(N)/n)
- Higher Q → More exploration of similar actions
- Shaped rewards guide search toward "warm" areas

---

## 📊 Comparison: Binary vs Shaped Rewards

### GreedySimilarityAgent:

| Metric | Binary (-1.0) | Shaped (-0.25) | Difference |
|--------|--------------|----------------|------------|
| **Step 3 decision** | Same | Same | None (no lookahead) |
| **Step 4 decision** | Same | Same | None (memory-based) |
| **Total score** | +1.0 | +1.75 | Better score only |
| **Learning** | ❌ Memory only | ❌ Memory only | Same mechanism |

**Verdict:** Shaped rewards don't help Greedy's decision-making, only final score.

### MCTSAgent:

| Metric | Binary (-1.0) | Shaped (-0.25) | Difference |
|--------|--------------|----------------|------------|
| **Step 3 decision** | Random | Guided toward "one away" | ✅ HELPS |
| **Q-value guidance** | All failures equal | "One away" better | ✅ DISTINGUISHES |
| **Exploration** | Uniform | Focused on promising | ✅ MORE EFFICIENT |
| **Success rate** | ~45% | ~55-60% | ✅ +10-15% |

**Verdict:** Shaped rewards SIGNIFICANTLY help MCTS explore better.

---

## 🧠 The Fundamental Difference

### GreedySimilarityAgent:
```
Decision at time t depends on:
  1. Current similarity scores (from SBERT)
  2. Failed guesses memory (binary: yes/no)
  
Reward at time t-1:
  ❌ Doesn't affect time t decision
  ✅ Only affects cumulative score
```

### MCTSAgent:
```
Decision at time t depends on:
  1. Similarity scores (for pruning candidates)
  2. Q-values from simulations
  3. UCB formula balancing Q vs exploration
  
Reward at time t-1:
  ✅ Updates Q-values
  ✅ Guides which branches to explore
  ✅ Distinguishes "close" from "far"
```

---

## 💡 Why "One Away" = -0.25 Helps MCTS

### Example Tree Search:

```
Root: [8 remaining words]
├─ Try Group A: [LIZARD, SPARROW, ROBIN, FINCH]
│  ├─ Simulation 1: -0.25 (one away)
│  ├─ Simulation 2: -0.25 (one away)
│  └─ Q(A) = -0.25, N(A) = 2
│
├─ Try Group B: [ROCK, PAPER, SCISSORS, LIZARD]
│  ├─ Simulation 1: -1.0 (random)
│  ├─ Simulation 2: -1.0 (random)
│  └─ Q(B) = -1.0, N(B) = 2
│
└─ UCB scores:
   UCB(A) = -0.25 + c√(ln(4)/2) = -0.25 + exploration
   UCB(B) = -1.0 + c√(ln(4)/2)  = -1.0 + exploration
   
   → UCB(A) > UCB(B)
   → Explore Group A variations more!
   
├─ Try Group A': [SWIFT, SPARROW, ROBIN, FINCH]  (swap LIZARD→SWIFT)
│  ├─ Simulation: +1.0 (correct!)
│  └─ Q(A') = +1.0, N(A') = 1
│
Final selection: Pick A' (highest Q-value found)
```

**Key:**
- Q(A) = -0.25 told MCTS: "You're warm, keep searching nearby"
- Q(B) = -1.0 told MCTS: "You're cold, try elsewhere"
- MCTS explored variations of A, found A' (correct!)

---

## 🎓 For CS 238 Report

### Hypothesis:
"Reward shaping should improve agents with lookahead (MCTS) but not single-step agents (Greedy)."

### Experiment:
1. Evaluate Greedy with binary vs shaped rewards
2. Evaluate MCTS with binary vs shaped rewards
3. Measure success rate, avg reward, avg mistakes

### Expected Results:
- **Greedy:** No change in success rate (~45% both)
- **MCTS:** +10-15% success rate (45% → 55-60%)

### Explanation:
- Greedy uses similarity + memory (no reward-guided search)
- MCTS uses Q-values to guide tree exploration
- "One away" signal helps MCTS find "nearby" correct answers
- Demonstrates importance of credit assignment in RL

---

## 🔑 Summary

**Step 3 → Step 4 Process:**

1. **What stayed the same:**
   - Remaining words (same 8)
   - SBERT embeddings (same vectors)
   - Similarity scores (same matrix)
   - Top candidates (same groups)

2. **What changed:**
   - Memory: [LIZARD, SPARROW, ROBIN, FINCH] marked failed
   - Agent skips #1, picks #2 instead
   - Swaps LIZARD → SWIFT
   - Gets correct answer!

3. **How rewards matter:**
   - For Greedy: Only in final score, not decisions
   - For MCTS: Directly in Q-values, guides search
   - Shaped rewards help agents WITH lookahead
   - No benefit for agents WITHOUT lookahead

**The "one away" reward (-0.25) is a signal that says:**
> "You're close! Keep searching in this neighborhood."

MCTS hears this. Greedy doesn't (no lookahead to use it). 🎯

