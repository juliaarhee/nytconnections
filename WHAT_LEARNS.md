# What the Agent CAN and CANNOT Learn

## Quick Answer

| Question | Answer | Why |
|----------|--------|-----|
| Will it repeat the **exact same guess** in the same game? | ❌ NO | Correct words get removed OR memory tracks failures |
| Will it try **different approaches** in the same game? | ✅ YES | MCTS explores alternatives during tree search |
| Will it **learn from previous games**? | ❌ NO | SBERT embeddings are frozen - no weight updates |
| Will it **recognize new patterns** (like ___ER)? | ❌ NO | Pattern detectors not trainable |

---

## Two Types of Learning

### Type 1: Within-Episode Learning ✅ (WORKS)

**What happens in a single game:**

```
Game Start:
  Words: [BOXER, BEAGLE, VIPER, POODLE, ...]
  
Step 1:
  Agent guesses: [BOXER, BEAGLE, POODLE, COLLIE]  (thinks: dogs!)
  Result: ❌ WRONG (correct was [BOXER, VIPER, COOPER, DIAPER])
  
Step 2:
  Agent sees SAME 16 words still available
  
  Basic Agent (no explicit memory):
    Might repeat same guess (uses same similarity scores)
    
  GreedyWithMemoryAgent:
    ✅ Remembers [BOXER, BEAGLE, POODLE, COLLIE] failed
    ✅ Suggests next-best group instead
    
  MCTS Agent:
    ✅ Tree search explores many alternatives
    ✅ Q-values guide away from bad choices
```

**Key Point**: Agent can adapt **within** a game by:
1. **Environment** removes correct words (can't repeat)
2. **Explicit memory** tracks failed guesses (GreedyWithMemoryAgent)
3. **Tree search** explores alternatives (MCTS)

---

### Type 2: Across-Episode Learning ❌ (DOESN'T WORK)

**What happens across multiple games:**

```
Game 1 (Tuesday):
  Puzzle: [BOXER, VIPER, COOPER, DIAPER, ...]
  
  SBERT embeddings (frozen):
    BOXER  → [0.45, 0.23, ..., -0.12]
    BEAGLE → [0.47, 0.25, ..., -0.11]  } High similarity
    VIPER  → [0.12, -0.56, ..., 0.78]  } Low similarity
  
  Agent guesses: [BOXER, BEAGLE, POODLE, COLLIE]  (dogs)
  Result: ❌ WRONG (should've been ___ER words)
  
  ❄️ SBERT weights: FROZEN - no update
  
Game 2 (Wednesday) - SAME PUZZLE:
  
  SBERT embeddings (still frozen):
    BOXER  → [0.45, 0.23, ..., -0.12]  } IDENTICAL!
    BEAGLE → [0.47, 0.25, ..., -0.11]  } No change
    VIPER  → [0.12, -0.56, ..., 0.78]  }
  
  Agent guesses: [BOXER, BEAGLE, POODLE, COLLIE]  (SAME!)
  Result: ❌ WRONG AGAIN
  
  ❄️ SBERT weights: STILL FROZEN
```

**Key Point**: Agent **cannot** learn across games because:
1. **SBERT embeddings** never update (frozen weights)
2. **No memory** persists between games (reset() clears all)
3. **No gradient flow** from rewards to feature extractor
4. **Pattern detectors** don't exist for non-semantic patterns

---

## Visual Comparison

### What DOES Update (Within Game)

```
┌─────────────────────────────────────────────┐
│  Environment State (changes each turn)      │
│  - Remaining words: [SALMON, BASS, ...]     │
│  - Solved categories: ["COLORS"]            │
│  - Mistakes used: 1                         │
│  ✅ CHANGES after each guess                │
└─────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────┐
│  Agent Memory (if using GreedyWithMemory)   │
│  - Failed guesses: {frozenset(...), ...}    │
│  ✅ UPDATES within episode                  │
│  ❌ RESETS at episode end                   │
└─────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────┐
│  MCTS Tree (temporary)                      │
│  - Visit counts: [50, 30, 20, ...]          │
│  - Q-values: [0.8, 0.3, 0.1, ...]           │
│  ✅ UPDATES during search                   │
│  ❌ DISCARDED after move selected           │
└─────────────────────────────────────────────┘
```

### What DOESN'T Update (Across Games)

```
┌─────────────────────────────────────────────┐
│  SBERT Embeddings (frozen neural network)   │
│  "dog"   → [0.23, -0.45, 0.67, ...]         │
│  "viper" → [0.12, -0.56, 0.34, ...]         │
│  ❄️ NEVER CHANGES                           │
└─────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────┐
│  Similarity Scores (derived from SBERT)     │
│  sim(dog, beagle) = 0.85                    │
│  sim(dog, viper)  = 0.23                    │
│  ❄️ ALWAYS THE SAME                         │
└─────────────────────────────────────────────┘
```

---

## Concrete Example

### Scenario: Agent Plays Puzzle with ___ER Category

```
Puzzle: [BOXER, VIPER, COOPER, DIAPER, BEAGLE, POODLE, ...]
Correct category: [BOXER, VIPER, COOPER, DIAPER] (___ER words)
```

#### Turn 1: First Guess

```python
# SBERT sees:
similarity_matrix = {
    (BOXER, BEAGLE): 0.85,  # Both animals in training data
    (BOXER, VIPER): 0.23,   # Different animal types
    (BOXER, COOPER): 0.15,  # Animal vs name
}

# Agent picks highest similarity group:
guess_1 = [BOXER, BEAGLE, POODLE, COLLIE]  # All dogs

# Result:
→ ❌ WRONG!
```

✅ **Within game**: Agent won't guess these exact 4 words again (if using memory)

❌ **Across games**: Agent will make **identical first guess** next time

#### Turn 2: Second Guess (Same Game)

```python
# If using GreedyWithMemoryAgent:
failed_guesses = {frozenset([BOXER, BEAGLE, POODLE, COLLIE])}

# Filter out failed guess:
candidates = [
    ([VIPER, COBRA, PYTHON, ANACONDA], score=0.88),  # All snakes
    ([BOXER, VIPER, COOPER, DIAPER], score=0.45),    # ___ER (but low!)
]

# Agent picks: [VIPER, COBRA, PYTHON, ANACONDA]
guess_2 = [VIPER, COBRA, PYTHON, ANACONDA]

# Still wrong, but DIFFERENT than guess 1!
→ ❌ WRONG (but at least not same mistake)
```

✅ **Adapts within game**: Tries different group

❌ **Still can't see pattern**: SBERT doesn't detect ___ER

---

## Why MCTS Helps (But Not Enough)

### MCTS Exploration Process

```
Root State: [16 words]

Simulation 1:
  Try action: [BOXER, BEAGLE, POODLE, COLLIE]
  → WRONG → reward = -1
  → Update: Q([BOXER, BEAGLE, ...]) = -1

Simulation 2:
  Try action: [RED, BLUE, GREEN, YELLOW]
  → CORRECT → reward = +1
  → Update: Q([RED, BLUE, ...]) = +1

Simulation 3:
  Try action: [MERCURY, SILVER, GOLD, PLATINUM]
  → CORRECT → reward = +1
  → Update: Q([MERCURY, ...]) = +1

After 100 simulations:
  Q([RED, BLUE, ...]) = +0.8  ← High!
  Q([MERCURY, ...]) = +0.7
  Q([BOXER, BEAGLE, ...]) = -0.3  ← Low!

→ Agent selects: [RED, BLUE, GREEN, YELLOW]
```

**What MCTS learns (temporarily):**
- ✅ "This action tends to succeed"
- ✅ "That action tends to fail"
- ✅ Balances exploration vs exploitation

**What MCTS does NOT learn:**
- ❌ Why actions succeed/fail (no representation learning)
- ❌ New patterns (still uses SBERT features)
- ❌ Knowledge doesn't persist to next game

---

## Summary Table

| Component | Updates Within Game? | Updates Across Games? | What It Learns |
|-----------|---------------------|----------------------|----------------|
| **Environment State** | ✅ YES | ❌ NO (reset) | Which words remain |
| **Agent Memory** | ✅ YES (if implemented) | ❌ NO (reset) | Failed guesses |
| **MCTS Visit Counts** | ✅ YES | ❌ NO (discarded) | Which actions explored |
| **MCTS Q-values** | ✅ YES | ❌ NO (discarded) | Which actions succeeded |
| **SBERT Embeddings** | ❌ NO | ❌ NO | (pre-trained, frozen) |
| **Similarity Scores** | ❌ NO | ❌ NO | (derived from frozen SBERT) |

---

## The Bottom Line

### ✅ **Agent CAN:**
1. Avoid repeating correct guesses (environment removes them)
2. Avoid repeating failed guesses (if using GreedyWithMemoryAgent)
3. Explore alternatives during MCTS tree search
4. Adapt strategy based on remaining words in current game

### ❌ **Agent CANNOT:**
1. Learn to recognize new patterns (___ER, ___ING)
2. Improve its representation of words
3. Remember lessons from previous games
4. Update SBERT weights based on game outcomes
5. Discover that "BOXER, VIPER, COOPER, DIAPER" should group together

### 🔑 **Key Insight:**
The agent learns **POLICY** (what actions to take) but not **REPRESENTATION** (what features to look at).

It's like a student who:
- ✅ CAN try different answers on the same test
- ❌ CANNOT study between tests to improve

To add true learning → need trainable feature extractor (see `pg_agent.py`)!

---

## Test It Yourself

```bash
# See within-episode adaptation
cd /Users/juliarhee/Documents/nytconnections
python test_learning.py

# See that same puzzle → same first guess
python -c "
from connections_rl.env import ConnectionsEnv
from connections_rl.agents import GreedySimilarityAgent
from connections_rl.data import load_puzzles

puzzles = load_puzzles()
env = ConnectionsEnv(puzzles=puzzles)
agent = GreedySimilarityAgent()

# Game 1
state = env.reset(puzzles[0])
action1 = agent.select_action(state, env)
words1 = [state['remaining_words'][i] for i in action1]

# Game 2 (reset)
agent.reset()
state = env.reset(puzzles[0])
action2 = agent.select_action(state, env)
words2 = [state['remaining_words'][i] for i in action2]

print(f'Game 1 first guess: {words1}')
print(f'Game 2 first guess: {words2}')
print(f'Identical? {words1 == words2}')
"
```

**Expected output:**
```
Game 1 first guess: ['RED', 'BLUE', 'GREEN', 'YELLOW']
Game 2 first guess: ['RED', 'BLUE', 'GREEN', 'YELLOW']
Identical? True
```

This proves: NO LEARNING ACROSS GAMES! 🎯

