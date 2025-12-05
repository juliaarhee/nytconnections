"""
Configuration and hyperparameters for the Connections RL project.

All tunable constants should be defined here for easy experimentation.
"""

from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "connections_rl" / "data"
PUZZLES_RAW_PATH = DATA_DIR / "puzzles_raw.json"
PUZZLES_PROCESSED_PATH = DATA_DIR / "puzzles_processed.json"

# =============================================================================
# ENVIRONMENT SETTINGS
# =============================================================================
MAX_MISTAKES = 4  # Game ends after this many wrong guesses
WORDS_PER_PUZZLE = 16
CATEGORIES_PER_PUZZLE = 4
WORDS_PER_CATEGORY = 4

# Reward structure
REWARD_CORRECT_GROUP = 1.0
REWARD_WRONG_GUESS = -1.0
REWARD_ONE_AWAY = -0.25  # Partial credit for 3/4 correct words
REWARD_PUZZLE_SOLVED = 10.0
REWARD_GAME_OVER = -10.0  # Failed to solve (ran out of mistakes)

# Toggle shaped rewards
USE_SHAPED_REWARDS = True  # Set to False for binary rewards

# =============================================================================
# EMBEDDING SETTINGS
# =============================================================================
# Model options: 'all-MiniLM-L6-v2' (fast), 'all-mpnet-base-v2' (better quality)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_CACHE_DIR = PROJECT_ROOT / ".embedding_cache"

# Fallback: if True, use random embeddings when model unavailable
USE_RANDOM_EMBEDDINGS_FALLBACK = True
RANDOM_EMBEDDING_DIM = 384  # Match MiniLM dimension

# =============================================================================
# MCTS HYPERPARAMETERS
# =============================================================================
MCTS_NUM_SIMULATIONS = 100  # Number of MCTS iterations per move
MCTS_EXPLORATION_CONSTANT = 1.4  # UCB exploration term (c)
MCTS_MAX_ACTIONS_PER_NODE = 20  # Prune action space to top-K candidates
MCTS_ROLLOUT_DEPTH = 4  # Max steps in rollout simulation
MCTS_ROLLOUT_POLICY = "greedy"  # Options: "random", "greedy"

# Progressive widening (optional): expand action set as visits increase
MCTS_USE_PROGRESSIVE_WIDENING = False
MCTS_PW_ALPHA = 0.5  # k(n) = n^alpha actions allowed at n visits

# =============================================================================
# GREEDY AGENT SETTINGS
# =============================================================================
GREEDY_TOP_K_CANDIDATES = 10  # Number of candidate groups to consider
GREEDY_USE_CLUSTERING = True  # Use clustering vs. simple seed expansion

# =============================================================================
# EVALUATION SETTINGS
# =============================================================================
EVAL_NUM_EPISODES = 100  # Default number of puzzles to evaluate on
EVAL_RANDOM_SEED = 42  # For reproducibility

# =============================================================================
# RANDOM SEED
# =============================================================================
RANDOM_SEED = 42

