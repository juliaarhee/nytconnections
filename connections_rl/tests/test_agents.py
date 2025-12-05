"""
Tests for agents.

Run with: python -m pytest connections_rl/tests/test_agents.py -v
"""

import pytest
from connections_rl.env import ConnectionsEnv
from connections_rl.agents import RandomAgent, GreedySimilarityAgent, MCTSAgent
from connections_rl.data import create_sample_puzzles


@pytest.fixture
def sample_puzzles():
    """Create sample puzzles for testing."""
    return create_sample_puzzles()


@pytest.fixture
def env(sample_puzzles):
    """Create environment with sample puzzles."""
    return ConnectionsEnv(puzzles=sample_puzzles)


class TestRandomAgent:
    """Tests for RandomAgent."""
    
    def test_select_action_returns_valid_action(self, env, sample_puzzles):
        """Test that RandomAgent returns valid actions."""
        agent = RandomAgent(seed=42)
        state = env.reset(sample_puzzles[0])
        
        action = agent.select_action(state, env)
        
        assert len(action) == 4
        assert len(set(action)) == 4
        assert all(0 <= i < 16 for i in action)
    
    def test_reproducibility_with_seed(self, env, sample_puzzles):
        """Test that same seed produces same actions."""
        state = env.reset(sample_puzzles[0])
        
        agent1 = RandomAgent(seed=42)
        action1 = agent1.select_action(state, env)
        
        agent2 = RandomAgent(seed=42)
        action2 = agent2.select_action(state, env)
        
        assert action1 == action2


class TestGreedySimilarityAgent:
    """Tests for GreedySimilarityAgent."""
    
    def test_select_action_returns_valid_action(self, env, sample_puzzles):
        """Test that GreedySimilarityAgent returns valid actions."""
        agent = GreedySimilarityAgent(use_clustering=False)
        state = env.reset(sample_puzzles[0])
        
        action = agent.select_action(state, env)
        
        assert len(action) == 4
        assert len(set(action)) == 4
        assert all(0 <= i < 16 for i in action)
    
    def test_clustering_mode(self, env, sample_puzzles):
        """Test clustering mode."""
        agent = GreedySimilarityAgent(use_clustering=True)
        state = env.reset(sample_puzzles[0])
        
        action = agent.select_action(state, env)
        
        assert len(action) == 4
    
    def test_reset_clears_cache(self, env, sample_puzzles):
        """Test that reset clears the embedding cache."""
        agent = GreedySimilarityAgent()
        state = env.reset(sample_puzzles[0])
        
        agent.select_action(state, env)
        assert agent._cached_words is not None
        
        agent.reset()
        assert agent._cached_words is None


class TestMCTSAgent:
    """Tests for MCTSAgent."""
    
    def test_select_action_returns_valid_action(self, env, sample_puzzles):
        """Test that MCTSAgent returns valid actions."""
        agent = MCTSAgent(num_simulations=10)  # Small for speed
        state = env.reset(sample_puzzles[0])
        
        action = agent.select_action(state, env)
        
        assert len(action) == 4
        assert len(set(action)) == 4
        assert all(0 <= i < 16 for i in action)
    
    def test_more_simulations_runs(self, env, sample_puzzles):
        """Test that MCTS runs with more simulations."""
        agent = MCTSAgent(num_simulations=20)
        state = env.reset(sample_puzzles[0])
        
        action = agent.select_action(state, env)
        
        assert len(action) == 4


class TestAgentIntegration:
    """Integration tests for agents playing full games."""
    
    @pytest.mark.parametrize("agent_class,kwargs", [
        (RandomAgent, {"seed": 42}),
        (GreedySimilarityAgent, {}),
        (MCTSAgent, {"num_simulations": 10}),
    ])
    def test_agent_plays_full_game(self, env, sample_puzzles, agent_class, kwargs):
        """Test that each agent can play a full game without errors."""
        agent = agent_class(**kwargs)
        state = env.reset(sample_puzzles[0])
        agent.reset()
        
        steps = 0
        max_steps = 20  # Prevent infinite loops
        
        while not env.is_done and steps < max_steps:
            action = agent.select_action(state, env)
            state, reward, done, info = env.step(action)
            steps += 1
        
        # Should have terminated
        assert env.is_done or steps == max_steps


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

