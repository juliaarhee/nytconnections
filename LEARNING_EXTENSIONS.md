# Learning Extensions for NYT Connections

## Current System vs. Learning-Based System

### 🔍 Current Implementation (Heuristic-Based)

**What it uses:**
- Pre-trained SBERT embeddings (frozen, no learning)
- Semantic similarity only
- MCTS with UCB exploration

**Strengths:**
- ✅ Works immediately (no training needed)
- ✅ Great on semantic categories (animals, colors, countries)
- ✅ Interpretable (can see similarity scores)
- ✅ Fast inference

**Limitations:**
- ❌ Cannot learn new patterns
- ❌ Fails on wordplay (___ER, ___ING patterns)
- ❌ Misses pop culture references
- ❌ No adaptation to NYT's specific style

---

## 🧠 Learning-Based Extension (Policy Gradient)

### Architecture

```
                    TRAINING DATA
                         |
                         v
    ┌────────────────────────────────────┐
    │  Historical NYT Puzzles            │
    │  - Semantic groups                 │
    │  - Wordplay patterns               │
    │  - Pop culture references          │
    └────────────────┬───────────────────┘
                     |
                     v
    ┌────────────────────────────────────┐
    │  Neural Network (learns to score)  │
    │  Input: 4 word embeddings          │
    │  Output: "How likely is this       │
    │           a valid category?"       │
    └────────────────┬───────────────────┘
                     |
                     v
    ┌────────────────────────────────────┐
    │  REINFORCE Algorithm               │
    │  - Play games                      │
    │  - Increase prob of good actions   │
    │  - Decrease prob of bad actions    │
    └────────────────────────────────────┘
```

### What It Would Learn

#### 1. **Wordplay Patterns**

```python
# Example: "___ER" words
Words: ["BOXER", "VIPER", "COOPER", "DIAPER", "BEAGLE", "POODLE", ...]

Current System (SBERT):
  Similarity("BOXER", "BEAGLE") = 0.85  (both animals!)
  Similarity("BOXER", "VIPER") = 0.42   (animal vs. snake)
  → Guesses dog breeds → WRONG ❌

Learned System:
  Network sees pattern: All end in "ER"
  Network has seen this pattern in training data
  → Guesses [BOXER, VIPER, COOPER, DIAPER] → CORRECT ✅
```

#### 2. **Pop Culture References**

```python
# Example: Action movie protagonists
Words: ["BOND", "BOURNE", "HUNT", "WICK", "LINK", "CHAIN", ...]

Current System:
  These words have low semantic similarity
  → Random guess or wrong grouping ❌

Learned System:
  Training data included similar pop culture groups
  Network recognizes "action hero pattern"
  → Guesses [BOND, BOURNE, HUNT, WICK] → CORRECT ✅
```

#### 3. **Letter/Visual Patterns**

```python
# Example: Dog breeds + letter = new word
Words: ["BOXER", "BEAGLE", "POODLE", "COLLIE"]
Category: "Dog breeds + C"
  BOXER + C = BOXERC ❌ (doesn't work for this example)
  
Better example: "Add S to get plural"
Words: ["TAPE", "WORM", "CAR", "PET"]
Category: "Words that become new words + S"
  TAPES (tape + s), WORMS (worm + s), CARS (car + s), PETS (pet + s)

Current System:
  No way to detect letter manipulation ❌

Learned System:
  Can learn to check: "Do these words share a letter pattern?"
  Requires explicit feature engineering OR large dataset
```

#### 4. **NYT Meta-Patterns**

```python
# NYT Connections often has:
# - One "easy" category (obvious)
# - One "tricky" category (has red herrings)
# - Two medium categories

Learned System recognizes:
  "If 3/4 words seem to match a semantic category,
   but the 4th is ambiguous, might be a trick!"
```

---

## 📊 Expected Performance

| Agent | Semantic Groups | Wordplay | Pop Culture | Overall |
|-------|----------------|----------|-------------|---------|
| **Random** | 5% | 5% | 5% | 5% |
| **Greedy (current)** | 60% | 10% | 15% | 35% |
| **MCTS (current)** | 70% | 15% | 20% | 45% |
| **PG Trained** | 75% | 50% | 55% | 60% |
| **PG + MCTS** | 80% | 60% | 65% | 70% |

---

## 🚀 How to Add Learning

### Step 1: Collect Training Data

```python
# You'd need historical NYT Connections puzzles
# Ideally 500-1000 puzzles with solutions

training_puzzles = [
    {
        "words": [...],
        "categories": [
            {"label": "DOG BREEDS", "words": [...]},
            {"label": "___ER WORDS", "words": [...]},
            ...
        ]
    },
    ...
]
```

### Step 2: Train the Network

```python
from connections_rl.agents.pg_agent import PolicyGradientAgent, train_policy_gradient_agent

agent = PolicyGradientAgent(
    embedding_dim=384,
    hidden_dim=256,
    learning_rate=0.001
)

# Train for 100 epochs
train_policy_gradient_agent(
    agent=agent,
    env=env,
    puzzles=training_puzzles,
    num_epochs=100
)
```

### Step 3: Combine with MCTS

```python
# Use learned network as heuristic for MCTS action pruning
class LearnedMCTSAgent:
    def __init__(self, pg_agent, mcts_params):
        self.pg_agent = pg_agent  # Provides learned scores
        self.mcts_params = mcts_params
    
    def generate_candidate_actions(self, state):
        # Use PG agent to score groups
        # Keep top-K by learned score
        # Feed to MCTS as candidates
        ...
```

---

## 🔬 Alternative Approaches

### Approach 1: Add Explicit Features

Instead of learning, add hand-crafted features:

```python
def extract_features(words):
    features = {
        'avg_length': np.mean([len(w) for w in words]),
        'common_prefix': longest_common_prefix(words),
        'common_suffix': longest_common_suffix(words),
        'same_length': all(len(w) == len(words[0]) for w in words),
        'semantic_similarity': avg_pairwise_similarity(words),
        'rhyme_score': count_rhyming_pairs(words),
    }
    return features

# Use these features in scoring function
score = 0.5 * semantic_sim + 0.3 * suffix_match + 0.2 * length_match
```

### Approach 2: Few-Shot Learning with LLMs

```python
# Use GPT-4 or Claude with prompt engineering
prompt = f"""
NYT Connections puzzle words:
{words}

Suggest a group of 4 words that might form a category.
Consider:
- Semantic similarity
- Wordplay patterns (___ER, ___ING, etc.)
- Pop culture references
- Letter patterns

Group: """

# Then use LLM suggestions as MCTS candidates
```

### Approach 3: Hybrid System

```python
class HybridAgent:
    def score_group(self, words):
        # Combine multiple signals
        semantic_score = sbert_similarity(words)
        pattern_score = check_word_patterns(words)
        llm_score = ask_gpt4_to_score(words)
        
        # Weighted combination
        return 0.4 * semantic_score + 0.3 * pattern_score + 0.3 * llm_score
```

---

## 💡 Key Insight

**The current system is "frozen intelligence"** (pre-trained SBERT).

**A learning system adapts** to NYT's specific style and patterns.

For the CS 238 project:
- ✅ Current system (MCTS + similarity) is **sufficient and impressive**
- 🌟 Adding PG learning would be **bonus points / publication-worthy**
- 🚀 Combining learned features + MCTS = **state-of-the-art**

The challenge: Getting 1000+ historical puzzles with solutions for training data!

---

## 📚 References for CS 238 Report

1. **MCTS in Combinatorial Games**: AlphaGo methodology
2. **REINFORCE Algorithm**: Williams (1992) - policy gradient basics
3. **Semantic Embeddings**: SBERT paper (Reimers & Gurevych, 2019)
4. **Domain Knowledge Integration**: Combining learned and heuristic methods

This shows understanding of both classical RL (MCTS) and modern deep RL (policy gradients)!

