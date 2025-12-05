# NYT Connections RL Project Guide

## CS 238 Final Project: Solving "Connections" with Reinforcement Learning

---

## 🎯 Executive Summary

**Objective:** Build an RL agent that solves the NYT Connections word puzzle game using Monte Carlo Tree Search (MCTS) as the primary approach, with baseline agents for comparison.

**Timeline Priority:** 
1. ✅ Working environment + data pipeline (MUST HAVE)
2. ✅ Baseline agents (MUST HAVE)  
3. ✅ MCTS agent (PRIMARY DELIVERABLE)
4. ⚡ Evaluation framework (MUST HAVE)
5. 🔮 Policy gradient agent (STRETCH ONLY)

---

## 📋 Game Rules (Critical Understanding)

```
┌─────────────────────────────────────────────────────────┐
│  NYT CONNECTIONS PUZZLE                                 │
├─────────────────────────────────────────────────────────┤
│  • 16 words displayed in a 4×4 grid                     │
│  • 4 hidden categories, each with exactly 4 words       │
│  • Player guesses groups of 4 words                     │
│  • Correct guess → category revealed, words removed     │
│  • Wrong guess → lose 1 life (max 4 mistakes allowed)   │
│  • Win: find all 4 categories                           │
│  • Lose: make 4 mistakes before solving                 │
└─────────────────────────────────────────────────────────┘
```

**Feedback Signals:**
- **Correct:** Category name revealed, 4 words removed
- **Incorrect:** Mistake counter incremented
- **"One Away" (optional):** 3 of 4 words were correct (partial credit signal)

---

## 🧠 POMDP Formulation

| Component | Definition |
|-----------|------------|
| **State** | Remaining words, solved categories, mistakes used, (optional) belief distribution |
| **Action** | Choose 4 distinct word indices from remaining words |
| **Observation** | Correct/incorrect feedback, possibly "one away" signal |
| **Reward** | +1 correct group, -1 wrong guess, +10 puzzle solved, -10 game over |
| **Horizon** | Finite (max 4 wrong + 4 correct = 8 guesses theoretically) |

---

## 📁 Project Structure

```
connections_rl/
├── __init__.py
├── config.py                      # Hyperparameters, constants, paths
├── requirements.txt               # Dependencies
│
├── data/
│   ├── __init__.py
│   ├── puzzles_raw.json           # Raw puzzle data
│   ├── puzzles_processed.json     # Processed for environment
│   └── data_loader.py             # Puzzle loading utilities
│
├── embeddings/
│   ├── __init__.py
│   └── embedding_utils.py         # SBERT, similarity functions
│
├── env/
│   ├── __init__.py
│   ├── connections_env.py         # Core game environment
│   └── state.py                   # State representation utilities
│
├── agents/
│   ├── __init__.py
│   ├── base_agent.py              # Abstract Agent interface
│   ├── random_agent.py            # Random baseline
│   ├── greedy_similarity_agent.py # Embedding-based greedy
│   ├── mcts_agent.py              # MCTS (main agent)
│   └── pg_agent.py                # Policy gradient (stretch)
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                 # Success rate, avg mistakes, etc.
│   └── evaluate_agents.py         # Run experiments
│
├── cli/
│   ├── __init__.py
│   └── play_cli.py                # Interactive demo
│
└── tests/
    ├── __init__.py
    ├── test_env.py
    ├── test_agents.py
    └── test_embeddings.py
```

---

## 🚀 Implementation Phases

### Phase 1: Environment & Data Pipeline

**Goal:** A working, testable game environment

**Deliverables:**
- [ ] `config.py` with all constants
- [ ] `data/puzzles_raw.json` with 5+ sample puzzles
- [ ] `data/data_loader.py` to load and validate puzzles
- [ ] `env/connections_env.py` with full Gym-style API
- [ ] `tests/test_env.py` passing all tests

**Puzzle Data Format:**
```json
{
  "id": "puzzle_001",
  "words": ["BASS", "TROUT", "PERCH", "PIKE", "RED", "BLUE", "GREEN", "YELLOW", ...],
  "categories": [
    {"label": "FRESHWATER FISH", "words": ["BASS", "TROUT", "PERCH", "PIKE"], "difficulty": 1},
    {"label": "COLORS", "words": ["RED", "BLUE", "GREEN", "YELLOW"], "difficulty": 2},
    ...
  ]
}
```

**Environment API:**
```python
class ConnectionsEnv:
    def reset(self, puzzle: dict = None) -> dict:
        """Reset environment. Returns initial state."""
        
    def step(self, action: tuple[int, int, int, int]) -> tuple[dict, float, bool, dict]:
        """Execute action. Returns (next_state, reward, done, info)."""
        
    def get_valid_actions(self, top_k: int = None) -> list[tuple]:
        """Return valid 4-word combinations (optionally pruned)."""
        
    def render(self) -> str:
        """Return human-readable game state."""
```

**Success Criteria:**
```python
# This code should run without errors
env = ConnectionsEnv()
state = env.reset()
action = env.get_valid_actions()[0]  # Get first valid action
next_state, reward, done, info = env.step(action)
print(f"Result: {info['result']}, Reward: {reward}")
```

---

### Phase 2: Embeddings & Similarity Utilities

**Goal:** Semantic word embeddings for similarity-based reasoning

**Deliverables:**
- [ ] `embeddings/embedding_utils.py` with SBERT integration
- [ ] Caching mechanism for embeddings
- [ ] Fallback for when SBERT unavailable
- [ ] `tests/test_embeddings.py` passing

**Core Functions:**
```python
def load_embedding_model(model_name: str = None) -> SentenceTransformer:
    """Load and cache embedding model."""

def encode_words(words: list[str], model=None) -> np.ndarray:
    """Encode words to embeddings. Shape: (n_words, embedding_dim)."""

def pairwise_cosine_similarity(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix."""

def find_most_similar_group(words: list[str], embeddings: np.ndarray, seed_idx: int, group_size: int = 4) -> list[int]:
    """Find most similar words to seed word."""

def cluster_into_groups(embeddings: np.ndarray, n_groups: int = 4) -> list[list[int]]:
    """Cluster embeddings into n groups using agglomerative clustering."""
```

---

### Phase 3: Baseline Agents

**Goal:** Establish performance baselines

**Deliverables:**
- [ ] `agents/base_agent.py` with abstract interface
- [ ] `agents/random_agent.py` 
- [ ] `agents/greedy_similarity_agent.py`
- [ ] `tests/test_agents.py` for both

**Agent Interface:**
```python
from abc import ABC, abstractmethod

class BaseAgent(ABC):
    @abstractmethod
    def select_action(self, state: dict, env) -> tuple[int, int, int, int]:
        """Select 4 word indices to guess."""
        pass
    
    def reset(self) -> None:
        """Reset agent state between episodes."""
        pass
    
    @property
    def name(self) -> str:
        return self.__class__.__name__
```

**Expected Baseline Performance:**
| Agent | Success Rate | Avg Mistakes |
|-------|--------------|--------------|
| Random | ~2-5% | ~3.5 |
| Greedy Similarity | ~20-40% | ~2.5 |

---

### Phase 4: MCTS Agent (PRIMARY FOCUS)

**Goal:** High-performance MCTS agent with pruned action space

**Deliverables:**
- [ ] `agents/mcts_agent.py` with configurable MCTS
- [ ] Action pruning heuristics
- [ ] Rollout policies
- [ ] Comprehensive logging for debugging

**MCTS Components:**

```python
@dataclass
class MCTSNode:
    state: dict                           # Environment state snapshot
    parent: Optional['MCTSNode']          # Parent node
    parent_action: Optional[tuple]        # Action that led here
    children: dict[tuple, 'MCTSNode']     # action -> child node
    visits: int = 0                       # N(s)
    total_value: float = 0.0              # W(s)
    prior: float = 1.0                    # P(s,a) from heuristic
    
    @property
    def q_value(self) -> float:
        return self.total_value / max(1, self.visits)
    
    def ucb_score(self, c: float = 1.4) -> float:
        if self.parent is None:
            return 0.0
        exploration = c * math.sqrt(math.log(self.parent.visits) / max(1, self.visits))
        return self.q_value + exploration
```

**MCTS Algorithm:**
```
for i in range(num_simulations):
    1. SELECTION: Traverse tree using UCB until leaf
    2. EXPANSION: Generate candidate actions (pruned by heuristic)
    3. SIMULATION: Rollout using fast policy (greedy/random)
    4. BACKPROPAGATION: Update visit counts and values
    
return argmax_a(visits(root, a))
```

**Action Pruning Strategies:**
1. **Top-K Similarity:** Only consider K most coherent-looking groups
2. **Cluster-based:** Generate groups from embedding clusters
3. **Hybrid:** Combine similarity scores with exploration noise

**Hyperparameters:**
```python
MCTS_CONFIG = {
    'num_simulations': 100,      # Number of MCTS iterations
    'exploration_constant': 1.4,  # UCB exploration term
    'max_actions_per_node': 20,   # Pruned action space size
    'rollout_depth': 4,           # Max rollout steps
    'rollout_policy': 'greedy',   # 'random' or 'greedy'
}
```

---

### Phase 5: Evaluation Framework

**Goal:** Rigorous comparison of agents

**Deliverables:**
- [ ] `evaluation/metrics.py` with all metrics
- [ ] `evaluation/evaluate_agents.py` main script
- [ ] Results logging and visualization

**Metrics:**
```python
@dataclass
class EpisodeResult:
    success: bool              # Did agent solve puzzle?
    num_guesses: int           # Total guesses made
    num_correct: int           # Correct guesses (0-4)
    num_mistakes: int          # Wrong guesses (0-4)
    total_reward: float        # Cumulative reward
    time_seconds: float        # Wall-clock time

def compute_metrics(results: list[EpisodeResult]) -> dict:
    return {
        'success_rate': mean([r.success for r in results]),
        'avg_guesses': mean([r.num_guesses for r in results]),
        'avg_mistakes': mean([r.num_mistakes for r in results]),
        'avg_reward': mean([r.total_reward for r in results]),
        'avg_time': mean([r.time_seconds for r in results]),
    }
```

**Evaluation Script Usage:**
```bash
python -m evaluation.evaluate_agents \
    --agents random greedy mcts \
    --num_episodes 100 \
    --output results.json
```

---

### Phase 6: CLI Demo

**Goal:** Interactive demonstration

**Deliverables:**
- [ ] `cli/play_cli.py` interactive game

**CLI Features:**
```
$ python -m cli.play_cli

NYT Connections Solver
======================
Choose mode:
  1. Watch agent play
  2. Play manually (get agent suggestions)
  3. Evaluate agent on puzzle set

Select agent: [random/greedy/mcts]
> mcts

Loading puzzle #42...

Remaining words:
  1.BASS   2.TROUT  3.RED    4.BLUE
  5.APPLE  6.PEAR   7.JAZZ   8.ROCK
  ...

Agent suggests: [BASS, TROUT, PERCH, PIKE]
Confidence: 0.87

Press Enter to submit, or type 4 numbers to override...
```

---

### Phase 7: (STRETCH) Policy Gradient Agent

**⚠️ ONLY IF ALL ABOVE IS COMPLETE AND WORKING**

**Approach:**
- Use REINFORCE with baseline
- State: concatenated word embeddings + game state features
- Action: score candidate groups (from heuristic generator)
- Train on synthetic puzzles or self-play

---

## ✅ Checkpoint Validation

### After Phase 1:
```python
from env.connections_env import ConnectionsEnv
from data.data_loader import load_puzzles

puzzles = load_puzzles()
env = ConnectionsEnv()

for puzzle in puzzles[:3]:
    state = env.reset(puzzle)
    done = False
    while not done:
        action = env.get_valid_actions()[0]
        state, reward, done, info = env.step(action)
    print(f"Puzzle complete. Reward: {reward}")
```

### After Phase 3:
```python
from agents.random_agent import RandomAgent
from agents.greedy_similarity_agent import GreedySimilarityAgent

agents = [RandomAgent(), GreedySimilarityAgent()]
for agent in agents:
    state = env.reset()
    done = False
    while not done:
        action = agent.select_action(state, env)
        state, reward, done, info = env.step(action)
    print(f"{agent.name}: {info}")
```

### After Phase 4:
```python
from agents.mcts_agent import MCTSAgent

mcts = MCTSAgent(num_simulations=50)
state = env.reset()
action = mcts.select_action(state, env)
print(f"MCTS chose: {action}")
```

---

## 🛠️ Technical Notes

### Handling Large Action Spaces

The full action space is C(16,4) = 1820 actions at the start. Pruning strategies:

1. **Embedding-based filtering:** Only consider groups with high internal similarity
2. **Progressive widening:** Start with few candidates, expand as MCTS progresses
3. **Prior distribution:** Weight candidates by similarity score

### Environment Cloning for MCTS

MCTS needs to simulate from arbitrary states:

```python
class ConnectionsEnv:
    def clone(self) -> 'ConnectionsEnv':
        """Create a deep copy for MCTS simulation."""
        new_env = ConnectionsEnv()
        new_env._remaining_words = self._remaining_words.copy()
        new_env._solved_categories = self._solved_categories.copy()
        new_env._mistakes = self._mistakes
        # ... copy all mutable state
        return new_env
```

### Reproducibility

```python
# config.py
RANDOM_SEED = 42

# In experiments
import numpy as np
import random
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
```

---

## 📊 Expected Results

| Agent | Success Rate | Avg Mistakes | Notes |
|-------|--------------|--------------|-------|
| Random | 2-5% | 3.5+ | Lower bound |
| Greedy | 20-40% | 2-3 | Similarity-based |
| MCTS (n=50) | 40-60% | 1.5-2.5 | Main result |
| MCTS (n=200) | 50-70% | 1-2 | Higher compute |

---

## 🔧 Dependencies

```
# requirements.txt
numpy>=1.21.0
sentence-transformers>=2.2.0
scikit-learn>=1.0.0
tqdm>=4.62.0
# Optional for stretch goal
torch>=1.10.0
```

---

## 📝 Report Outline (for CS 238)

1. **Introduction:** Problem motivation, game rules
2. **Related Work:** Word games + RL, MCTS applications
3. **Method:**
   - POMDP formulation
   - State/action representation
   - MCTS algorithm with pruning
   - Baseline agents
4. **Experiments:**
   - Dataset description
   - Evaluation metrics
   - Results table
   - Ablation studies (e.g., num_simulations, exploration constant)
5. **Discussion:** What worked, what didn't, future work
6. **Conclusion**

---

## 🚨 Common Pitfalls to Avoid

1. **Action index mapping:** Keep track of original vs. current word indices
2. **State mutation:** Always copy state before MCTS simulation
3. **Embedding caching:** Don't recompute embeddings every step
4. **MCTS memory:** Clear tree between puzzles
5. **Evaluation leakage:** Don't tune hyperparameters on test puzzles

---

## Getting Started

Run these commands to initialize the project:

```bash
cd /Users/juliarhee/Documents/nytconnections
pip install -r requirements.txt

# Test environment
python -c "from connections_rl.env import ConnectionsEnv; print('✅ Environment OK')"

# Run evaluation
python -m connections_rl.evaluation.evaluate_agents
```

