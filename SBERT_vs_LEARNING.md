# Visual Comparison: Why SBERT Cannot Learn New Patterns

## 🔬 The Learning Process Visualized

### How SBERT Was Trained (By Researchers, Not Us)

```
STEP 1: SBERT Training (Happened Once, Years Ago)
═══════════════════════════════════════════════════

Training Data: 1 Billion sentence pairs from internet text
┌────────────────────────────────────────────────┐
│ "The dog ran fast" ↔ "The canine sprinted"    │ → Similar
│ "Python is a language" ↔ "Java is a language" │ → Similar  
│ "I like pizza" ↔ "Quantum mechanics is hard"  │ → Different
│ "Red is a color" ↔ "Blue is a color"          │ → Similar
└────────────────────────────────────────────────┘
                      ↓
         [Deep Neural Network Training]
         Loss: Make similar → close embeddings
               Make different → far embeddings
                      ↓
         Updates weights for 1 million steps
                      ↓
┌────────────────────────────────────────────────┐
│          FINAL FROZEN MODEL                     │
│  "dog" → [0.23, -0.45, 0.67, ..., 0.12]       │
│  "canine" → [0.25, -0.43, 0.69, ..., 0.11]    │  ← Similar!
│  "pizza" → [-0.89, 0.34, -0.12, ..., 0.56]    │  ← Different!
└────────────────────────────────────────────────┘
         Model is saved and published
         Weights are now FROZEN ❄️
```

### What We Do (Using Frozen SBERT)

```
STEP 2: Our System (Using Frozen Model)
═══════════════════════════════════════

Game Puzzle:
┌────────────────────────────────────────────────┐
│ Words: [BOXER, VIPER, COOPER, DIAPER,          │
│         BEAGLE, POODLE, COLLIE, HUSKY, ...]    │
└────────────────────────────────────────────────┘
                      ↓
         Load FROZEN SBERT model ❄️
         (No training, just inference)
                      ↓
┌────────────────────────────────────────────────┐
│ Embeddings (FIXED, CANNOT CHANGE):             │
│  "BOXER"  → [0.45, 0.23, ..., -0.12]          │
│  "BEAGLE" → [0.47, 0.25, ..., -0.11]          │ ← Similar (dogs)
│  "VIPER"  → [0.12, -0.56, ..., 0.78]          │ ← Different (snake)
│  "COOPER" → [-0.23, 0.67, ..., 0.34]          │ ← Different (name)
└────────────────────────────────────────────────┘
                      ↓
         Compute similarities:
         sim(BOXER, BEAGLE) = 0.85  ← HIGH!
         sim(BOXER, VIPER)  = 0.23  ← LOW
                      ↓
         Agent thinks: "BOXER and BEAGLE belong together"
                      ↓
         Agent guesses: [BOXER, BEAGLE, POODLE, COLLIE]
                      ↓
         Environment: ❌ WRONG!
         Correct: [BOXER, VIPER, COOPER, DIAPER] (___ER words)
                      ↓
         🔒 SBERT weights: STILL FROZEN ❄️
         Next game: SAME MISTAKE!
```

---

## 🧊 Why Frozen = Cannot Learn

### Iteration 1: First Game

```
Words: [BOXER, BEAGLE, VIPER, ...]

SBERT Embeddings (frozen):
  BOXER  → [0.45, 0.23, ...]  }
  BEAGLE → [0.47, 0.25, ...]  } Very similar (both in animal contexts)
  VIPER  → [0.12, -0.56, ...] } Different

Agent: "BOXER and BEAGLE are similar → same category"
Guess: [BOXER, BEAGLE, POODLE, COLLIE]
Result: ❌ WRONG

SBERT weights: [w₁=0.234, w₂=-0.567, ..., w₁₀₀₀₀₀₀=0.123]
               ↑ FROZEN ❄️ No gradient, no update
```

### Iteration 100: After 100 Games

```
Words: [MAKER, TAKER, SHAKER, BREAKER, DOG, CAT, ...]

SBERT Embeddings (STILL frozen):
  MAKER   → [0.34, -0.12, ...]  }
  DOG     → [0.45, 0.23, ...]   } Still thinks DOG is most similar
  TAKER   → [0.37, -0.15, ...]  } to other dogs, not to ___ER words!

Agent: "DOG doesn't match ___ER pattern... but I don't know that pattern exists!"
Guess: [DOG, CAT, BIRD, FISH]  (semantic category)
Result: Maybe ❌ if ___ER was correct

SBERT weights: [w₁=0.234, w₂=-0.567, ..., w₁₀₀₀₀₀₀=0.123]
               ↑ STILL FROZEN ❄️ Same as iteration 1!
```

**Key Point**: After 100 games, SBERT embeddings are **identical** to game 1!

---

## 🔥 How Learning Would Work

### With Trainable Network

```
TRAINING GAME 1:
════════════════

Words: [BOXER, VIPER, COOPER, DIAPER, ...]

Initial Network (random weights):
  BOXER  → [0.45, 0.23, ...]  }
  BEAGLE → [0.47, 0.25, ...]  } Similar (by chance)

Agent: "BOXER and BEAGLE similar → guess them"
Guess: [BOXER, BEAGLE, POODLE, COLLIE]
Result: ❌ WRONG! Correct was [BOXER, VIPER, COOPER, DIAPER]

LEARNING HAPPENS:
  Loss = CrossEntropy([BOXER, BEAGLE, ...], [BOXER, VIPER, ...])
  Gradients: ∂Loss/∂weights → tells network to adjust
  
  Network updates:
    ↓ Decrease similarity(BOXER, BEAGLE)
    ↑ Increase similarity(BOXER, VIPER)
    ↑ Increase similarity(BOXER, COOPER)
    (By updating shared "ER" feature detector)

Updated weights: [w₁=0.240, w₂=-0.560, ..., w_ER=0.567]
                                          ↑ NEW! Detects ER pattern


TRAINING GAME 10:
═════════════════

Words: [MAKER, TAKER, SHAKER, BREAKER, ...]

Network (after 10 games of learning):
  MAKER  → [0.34, -0.12, ..., 0.87]  }
  TAKER  → [0.33, -0.13, ..., 0.89]  } High on "ER detector" feature!
  DOG    → [0.45, 0.23, ..., 0.01]  } Low on "ER detector"

Agent: "MAKER and TAKER have high ER feature → group them!"
Guess: [MAKER, TAKER, SHAKER, BREAKER]
Result: ✅ CORRECT!

Network continues to improve with more games...
```

---

## 🎯 The Fundamental Difference

### Information Flow in Current System

```
Game Outcome
     ↓
  Reward
     ↓
MCTS Updates:
  - Visit counts ✓
  - Q-values ✓
     ↓
  ✗✗✗ NO PATH TO SBERT ✗✗✗
     ↓
SBERT Weights
  (Frozen ❄️)
```

**Problem**: Reward signal never reaches SBERT! No learning possible.

### Information Flow in Learning System

```
Game Outcome
     ↓
  Reward
     ↓
  Loss = -reward * log_prob(action)
     ↓
  Backpropagation
     ↓
∂Loss/∂network_weights
     ↓
Gradient Descent Update
     ↓
Network Weights (trainable parameters)
  ↓         ↓           ↓
Semantic  Pattern   Length
Features  Features  Features
  ↓         ↓           ↓
Better representations for future games!
```

**Solution**: Reward flows through network, enabling learning!

---

## 📊 Concrete Example

### Puzzle: Words Ending in "ER"

```
Words: [BOXER, VIPER, COOPER, DIAPER, BEAGLE, POODLE, HUSKY, BIRD]
Correct Category: [BOXER, VIPER, COOPER, DIAPER]

═══════════════════════════════════════════════════════════════

SBERT (Frozen) sees:
  - BOXER = dog breed (from training on text about boxing/dogs)
  - VIPER = snake (from training on text about snakes)
  - COOPER = name (from training on text about people)
  - DIAPER = baby product (from training on text about babies)

Similarity Matrix (frozen SBERT):
         BOXER  VIPER  COOPER  DIAPER  BEAGLE
BOXER     1.0    0.3    0.2     0.1     0.9  ← High! (both animals in training)
VIPER     0.3    1.0    0.2     0.1     0.4
COOPER    0.2    0.2    1.0     0.1     0.2
DIAPER    0.1    0.1    0.1     1.0     0.1
BEAGLE    0.9    0.4    0.2     0.1     1.0

Agent picks: [BOXER, BEAGLE] as most similar → ❌ WRONG

═══════════════════════════════════════════════════════════════

LEARNED NETWORK sees:
  - BOXER = [semantic: dog/fighter, pattern: ends_in_ER]
  - VIPER = [semantic: snake, pattern: ends_in_ER]
  - COOPER = [semantic: name, pattern: ends_in_ER]
  - DIAPER = [semantic: baby_item, pattern: ends_in_ER]

Similarity Matrix (learned network):
         BOXER  VIPER  COOPER  DIAPER  BEAGLE
BOXER     1.0    0.8    0.8     0.8     0.3  ← Lower! (learned ER > semantic)
VIPER     0.8    1.0    0.8     0.8     0.1
COOPER    0.8    0.8    1.0     0.8     0.1
DIAPER    0.8    0.8    0.8     1.0     0.1
BEAGLE    0.3    0.1    0.1     0.1     1.0

Agent picks: [BOXER, VIPER, COOPER, DIAPER] → ✅ CORRECT!
```

---

## 🔑 Key Takeaways

### 1. SBERT's Training ≠ Our Task

```
SBERT trained on: "Understand natural language semantics"
  → Good at: synonyms, semantic categories
  → Bad at: wordplay, patterns, game-specific rules

Our task: "Find NYT Connections categories"
  → Needs: semantics + wordplay + patterns
  → SBERT only provides semantics
```

### 2. Frozen = Fixed Representation

```
Frozen model = Fixed lens to view the world

It's like wearing glasses with a specific prescription:
- ✓ You can see things clearly (semantic similarity)
- ✗ But you can't see infrared (wordplay patterns)
- ✗ No amount of practice will let you see infrared
- ✗ You need different glasses (learned features)
```

### 3. What Actually Learns in Current System

```
Component           | Learns? | What it learns
--------------------|---------|----------------------------------
SBERT embeddings    | ❌ NO   | (frozen, pre-trained)
MCTS visit counts   | ✓ YES   | Which actions are visited more
MCTS Q-values       | ✓ YES   | Expected reward of actions
Action selection    | ✓ YES   | Policy over actions
Feature extraction  | ❌ NO   | Still uses frozen SBERT

Bottom line: Learns POLICY, not REPRESENTATION
```

### 4. Why This Matters for POMDP

```
POMDP has:
  - True state (hidden categories)
  - Observations (words)
  - Belief state (probability over categories)

Our belief state is:
  b(s) = P(categories | words, SBERT_features)
                                ^^^^^^^^^^^^^^
                                These are frozen!

If SBERT features don't capture a pattern,
the pattern is INVISIBLE to our belief state.

It's like playing poker with some cards face-down
AND some cards hidden behind frosted glass.
You literally cannot observe them!
```

---

## 💡 Summary

**How does SBERT learn semantic similarity?**
- Pre-trained on 1B+ text pairs
- Learns: words in similar contexts → similar embeddings
- Trained once, then frozen

**Why can't it learn new patterns?**
- Weights are frozen ❄️
- No gradient flow from game rewards
- Representation is fixed at training time
- Only sees patterns that existed in pre-training data

**What patterns does it miss?**
- ❌ Wordplay (___ER, ___ING)
- ❌ Letter patterns
- ❌ Pop culture references
- ❌ NYT-specific meta-patterns
- ❌ Any pattern not in original training corpus

**How to fix it?**
- Make encoder trainable
- Train on actual NYT puzzles
- Use policy gradient with end-to-end learning
- Accept trade-off: need more data, more compute

For your CS 238 project, this frozen approach is **perfectly fine** and demonstrates sophisticated RL (MCTS) without requiring massive training data. Adding learning would be impressive bonus work! 🚀

