"""
Policy Gradient Agent (STRETCH GOAL)

Agent that learns to recognize patterns beyond semantic similarity
through reinforcement learning (REINFORCE algorithm).

This agent would learn patterns like:
- Wordplay (___ER, ___ING)
- Pop culture references
- Phonetic/visual similarities
- Historical NYT Connections patterns
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List

from .base_agent import BaseAgent
from connections_rl.embeddings import encode_words


class GroupScoringNetwork(nn.Module):
    """
    Neural network that scores candidate word groups.
    
    Architecture:
    - Input: Concatenated word embeddings (4 words × 384 dims = 1536)
    - Hidden layers with attention to capture interactions
    - Output: Scalar score for this group (logit)
    
    This network learns to recognize:
    1. Semantic similarity (like SBERT)
    2. Structural patterns (word length, letters, etc.)
    3. Historical patterns from training data
    """
    
    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 256):
        super().__init__()
        
        # Process each word
        self.word_encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Process the group (4 words combined)
        self.group_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # Score for this group
        )
    
    def forward(self, word_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Score a batch of word groups.
        
        Args:
            word_embeddings: Tensor of shape (batch_size, 4, embedding_dim)
            
        Returns:
            scores: Tensor of shape (batch_size,)
        """
        batch_size = word_embeddings.size(0)
        
        # Encode each word independently
        # Shape: (batch_size, 4, hidden_dim)
        word_features = self.word_encoder(word_embeddings)
        
        # Flatten to combine all 4 words
        # Shape: (batch_size, 4 * hidden_dim)
        group_features = word_features.view(batch_size, -1)
        
        # Score the group
        # Shape: (batch_size, 1) -> (batch_size,)
        scores = self.group_scorer(group_features).squeeze(-1)
        
        return scores


class PolicyGradientAgent(BaseAgent):
    """
    REINFORCE agent that learns to solve Connections.
    
    Training Process:
    1. Play many games, recording (state, action, reward)
    2. For successful episodes, increase probability of chosen actions
    3. For failed episodes, decrease probability
    4. Network gradually learns what makes a good group
    
    Key Innovation: Can learn non-semantic patterns that SBERT misses!
    """
    
    def __init__(
        self,
        embedding_dim: int = 384,
        hidden_dim: int = 256,
        learning_rate: float = 0.001,
        top_k_candidates: int = 20,
    ):
        self.embedding_dim = embedding_dim
        self.network = GroupScoringNetwork(embedding_dim, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        self.top_k_candidates = top_k_candidates
        
        # Episode memory for REINFORCE
        self.episode_log_probs = []
        self.episode_rewards = []
    
    def select_action(
        self,
        state: dict,
        env,
        training: bool = False
    ) -> Tuple[int, int, int, int]:
        """
        Select action using learned policy.
        
        If training=True, samples from distribution (exploration).
        If training=False, picks highest-scoring group (exploitation).
        """
        words = state["remaining_words"]
        n_words = len(words)
        
        if n_words < 4:
            raise RuntimeError(f"Not enough words: {n_words}")
        
        # Get word embeddings
        embeddings = encode_words(words)
        
        # Generate candidate groups (could use heuristics to prune)
        from itertools import combinations
        all_combos = list(combinations(range(n_words), 4))
        
        # Limit candidates for efficiency
        if len(all_combos) > self.top_k_candidates:
            # Could use similarity heuristic here
            import random
            all_combos = random.sample(all_combos, self.top_k_candidates)
        
        # Score each candidate group using the network
        candidate_embeddings = []
        for combo in all_combos:
            group_emb = np.stack([embeddings[i] for i in combo])
            candidate_embeddings.append(group_emb)
        
        # Batch process
        candidate_embeddings = torch.FloatTensor(np.array(candidate_embeddings))
        # Shape: (num_candidates, 4, embedding_dim)
        
        with torch.no_grad() if not training else torch.enable_grad():
            scores = self.network(candidate_embeddings)
            # Shape: (num_candidates,)
        
        if training:
            # Sample from softmax distribution (exploration)
            probs = torch.softmax(scores / 0.5, dim=0)  # Temperature = 0.5
            action_idx = torch.multinomial(probs, 1).item()
            
            # Log probability for REINFORCE update
            log_prob = torch.log(probs[action_idx])
            self.episode_log_probs.append(log_prob)
        else:
            # Pick best action (exploitation)
            action_idx = torch.argmax(scores).item()
        
        return all_combos[action_idx]
    
    def record_reward(self, reward: float):
        """Record reward for the last action (for training)."""
        self.episode_rewards.append(reward)
    
    def update_policy(self):
        """
        Update policy using REINFORCE algorithm.
        
        The key insight: increase probability of actions that led to high rewards.
        """
        if len(self.episode_log_probs) == 0:
            return
        
        # Compute returns (cumulative future rewards)
        returns = []
        G = 0
        for r in reversed(self.episode_rewards):
            G = r + 0.99 * G  # Discount factor = 0.99
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns)
        
        # Normalize returns (stabilizes training)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # REINFORCE update: maximize expected return
        policy_loss = []
        for log_prob, G in zip(self.episode_log_probs, returns):
            policy_loss.append(-log_prob * G)
        
        loss = torch.stack(policy_loss).sum()
        
        # Backprop and optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Clear episode memory
        self.episode_log_probs = []
        self.episode_rewards = []
    
    def reset(self):
        """Reset episode memory."""
        # Don't clear log_probs/rewards here - wait for update_policy()
        pass
    
    @property
    def name(self) -> str:
        return "PolicyGradientAgent"


# =============================================================================
# TRAINING SCRIPT (would go in separate file)
# =============================================================================

def train_policy_gradient_agent(
    agent: PolicyGradientAgent,
    env,
    puzzles: List[dict],
    num_epochs: int = 100,
):
    """
    Train the policy gradient agent on a set of puzzles.
    
    This is where the agent LEARNS patterns beyond semantic similarity!
    """
    for epoch in range(num_epochs):
        epoch_rewards = []
        
        for puzzle in puzzles:
            state = env.reset(puzzle)
            agent.reset()
            
            episode_reward = 0
            
            # Play one episode
            while not env.is_done:
                action = agent.select_action(state, env, training=True)
                state, reward, done, info = env.step(action)
                
                agent.record_reward(reward)
                episode_reward += reward
            
            # Update policy after episode
            agent.update_policy()
            epoch_rewards.append(episode_reward)
        
        avg_reward = np.mean(epoch_rewards)
        print(f"Epoch {epoch+1}/{num_epochs}, Avg Reward: {avg_reward:.2f}")
    
    print("Training complete!")


# =============================================================================
# WHAT THIS LEARNS
# =============================================================================

"""
After training on ~1000 puzzles, the network would learn to recognize:

1. SEMANTIC PATTERNS (already in SBERT):
   - Colors, animals, fruits → Similar embeddings

2. STRUCTURAL PATTERNS (NEW!):
   - Word length: [BEAR, DEER, LION, SEAL] (4 letters)
   - Endings: [BOXER, VIPER, DIAPER, COOPER] (___ER)
   - Starts: [PREFIX, PRESENT, PREVIOUS, PRESCHOOL] (PRE___)

3. POP CULTURE (NEW!):
   - [BOND, BOURNE, HUNT, WICK] (Action movie characters)
   - Network learns from historical puzzles that these group together

4. META-PATTERNS (NEW!):
   - NYT often makes "tricky" categories with 1-2 words that seem like
     they belong elsewhere
   - Network learns to recognize these red herrings

EXAMPLE:
  Words: BOXER, BEAGLE, POODLE, VIPER, COOPER, DIAPER
  
  SBERT Agent:
    Guesses: [BOXER, BEAGLE, POODLE] + random → WRONG (dogs)
  
  Trained PG Agent:
    Learns: "___ER pattern is common in NYT Connections"
    Guesses: [BOXER, VIPER, COOPER, DIAPER] → CORRECT!
"""


if __name__ == "__main__":
    print("Policy Gradient Agent - STRETCH GOAL")
    print("=" * 60)
    print("This agent can LEARN patterns beyond semantic similarity!")
    print()
    print("To use:")
    print("1. Generate training data (play 1000+ games)")
    print("2. Train network using REINFORCE")
    print("3. Evaluate on held-out test set")
    print()
    print("Expected improvement: 40% → 60%+ success rate")

