# NYT Connections RL

**CS 238 Final Project: Solving "Connections" with Reinforcement Learning**

This project implements an RL-based solver for the NYT Connections word puzzle game, with a focus on Monte Carlo Tree Search (MCTS).

## 🎮 Game Overview

NYT Connections presents 16 words that must be grouped into 4 categories of 4 words each. Players have at most 4 incorrect guesses before the game ends.

## 📁 Project Structure

```
connections_rl/
├── config.py                   # Hyperparameters and constants
├── data/
│   ├── data_loader.py          # Puzzle loading utilities
│   └── puzzles_raw.json        # Sample puzzles
├── embeddings/
│   └── embedding_utils.py      # SBERT embeddings and similarity
├── env/
│   └── connections_env.py      # Game environment
├── agents/
│   ├── base_agent.py           # Abstract agent interface
│   ├── random_agent.py         # Random baseline
│   ├── greedy_similarity_agent.py  # Embedding-based greedy
│   └── mcts_agent.py           # Monte Carlo Tree Search
├── evaluation/
│   ├── metrics.py              # Evaluation metrics
│   └── evaluate_agents.py      # Comparison scripts
├── cli/
│   └── play_cli.py             # Interactive demo
└── tests/
    ├── test_env.py
    └── test_agents.py
```

## 🚀 Quick Start

### Installation

```bash
cd nytconnections
pip install -r requirements.txt
```

### Run the Interactive Demo

```bash
# Watch the greedy agent play
python -m connections_rl.cli.play_cli --mode watch --agent greedy

# Watch MCTS agent play
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 50

# Play manually with agent suggestions
python -m connections_rl.cli.play_cli --mode play --agent greedy
```

### Evaluate Agents

```bash
# Compare all agents
python -m connections_rl.evaluation.evaluate_agents --agents random greedy mcts --num-episodes 5

# Evaluate specific agent
python -m connections_rl.evaluation.evaluate_agents --agents mcts --mcts-simulations 100
```

### Run Tests

```bash
python -m pytest connections_rl/tests/ -v
```

## 🤖 Agents

| Agent | Description | Expected Performance |
|-------|-------------|---------------------|
| **RandomAgent** | Random guesses | ~2-5% success |
| **GreedySimilarityAgent** | Groups by semantic similarity | ~20-40% success |
| **MCTSAgent** | Monte Carlo Tree Search | ~40-70% success |

## 🔧 Configuration

Key hyperparameters in `config.py`:

```python
# MCTS Settings
MCTS_NUM_SIMULATIONS = 100     # Iterations per move
MCTS_EXPLORATION_CONSTANT = 1.4  # UCB exploration term
MCTS_MAX_ACTIONS_PER_NODE = 20   # Pruned action space

# Rewards
REWARD_CORRECT_GROUP = 1.0
REWARD_WRONG_GUESS = -1.0
REWARD_PUZZLE_SOLVED = 10.0
```

## 📊 POMDP Formulation

- **State:** Remaining words, solved categories, mistakes used
- **Action:** Select 4 word indices to guess as a group
- **Observation:** Correct/incorrect feedback
- **Reward:** +1 correct, -1 wrong, +10 solved, -10 game over

## 📝 Usage Examples

### Using the Environment

```python
from connections_rl.env import ConnectionsEnv
from connections_rl.data import load_puzzles

env = ConnectionsEnv()
state = env.reset()

# Get valid actions
actions = env.get_valid_actions(top_k=10)

# Take a step
action = (0, 1, 2, 3)  # Indices of 4 words
next_state, reward, done, info = env.step(action)

print(f"Result: {info['result']}, Reward: {reward}")
```

### Using Agents

```python
from connections_rl.agents import MCTSAgent, GreedySimilarityAgent
from connections_rl.env import ConnectionsEnv

env = ConnectionsEnv()
agent = MCTSAgent(num_simulations=50)

state = env.reset()
while not env.is_done:
    action = agent.select_action(state, env)
    state, reward, done, info = env.step(action)
```

## 🎓 For CS 238

This project demonstrates:
1. **POMDP formulation** of a word puzzle game
2. **Monte Carlo Tree Search** with domain-specific pruning
3. **Semantic embeddings** for action space reduction
4. **Evaluation framework** for comparing decision-making strategies

## 📜 License

MIT License - Created for CS 238: Decision Making Under Uncertainty

