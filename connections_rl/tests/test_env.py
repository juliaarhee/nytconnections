"""
Tests for the Connections environment.

Run with: python -m pytest connections_rl/tests/test_env.py -v
"""

import pytest
from connections_rl.env import ConnectionsEnv
from connections_rl.data import create_sample_puzzles


@pytest.fixture
def sample_puzzles():
    """Create sample puzzles for testing."""
    return create_sample_puzzles()


@pytest.fixture
def env(sample_puzzles):
    """Create environment with sample puzzles."""
    return ConnectionsEnv(puzzles=sample_puzzles)


class TestConnectionsEnv:
    """Tests for ConnectionsEnv."""
    
    def test_reset_returns_valid_state(self, env, sample_puzzles):
        """Test that reset returns a valid initial state."""
        state = env.reset(sample_puzzles[0])
        
        assert "remaining_words" in state
        assert "remaining_indices" in state
        assert "solved_categories" in state
        assert "mistakes_used" in state
        assert "max_mistakes" in state
        
        assert len(state["remaining_words"]) == 16
        assert len(state["remaining_indices"]) == 16
        assert len(state["solved_categories"]) == 0
        assert state["mistakes_used"] == 0
        assert state["max_mistakes"] == 4
    
    def test_correct_guess_removes_words(self, env, sample_puzzles):
        """Test that a correct guess removes words."""
        puzzle = sample_puzzles[0]
        state = env.reset(puzzle)
        
        # Find indices of first category's words
        first_cat_words = puzzle["categories"][0]["words"]
        action_indices = []
        for word in first_cat_words:
            idx = state["remaining_words"].index(word)
            action_indices.append(idx)
        
        action = tuple(action_indices)
        next_state, reward, done, info = env.step(action)
        
        assert info["result"] == "correct"
        assert reward > 0
        assert len(next_state["remaining_words"]) == 12
        assert len(next_state["solved_categories"]) == 1
    
    def test_wrong_guess_increments_mistakes(self, env, sample_puzzles):
        """Test that wrong guesses increment mistakes."""
        state = env.reset(sample_puzzles[0])
        
        # Make a random guess (likely wrong)
        action = (0, 1, 2, 3)  # First 4 words
        next_state, reward, done, info = env.step(action)
        
        # If incorrect, mistakes should increment
        if info["result"] == "incorrect":
            assert next_state["mistakes_used"] == 1
            assert reward < 0
    
    def test_game_ends_after_max_mistakes(self, env, sample_puzzles):
        """Test that game ends after max mistakes."""
        state = env.reset(sample_puzzles[0])
        
        # Make 4 wrong guesses
        for _ in range(4):
            if env.is_done:
                break
            # Try first 4 remaining words (likely wrong)
            action = (0, 1, 2, 3)
            state, reward, done, info = env.step(action)
            if info["result"] == "correct":
                # If we got lucky, break
                continue
        
        # After 4 mistakes, game should be done
        if env._mistakes_used >= 4:
            assert env.is_done
    
    def test_clone_creates_independent_copy(self, env, sample_puzzles):
        """Test that clone creates an independent copy."""
        env.reset(sample_puzzles[0])
        
        # Clone and modify
        cloned = env.clone()
        cloned._mistakes_used = 3
        
        # Original should be unchanged
        assert env._mistakes_used == 0
        assert cloned._mistakes_used == 3
    
    def test_get_valid_actions(self, env, sample_puzzles):
        """Test that get_valid_actions returns valid combinations."""
        env.reset(sample_puzzles[0])
        
        actions = env.get_valid_actions()
        
        # Should have C(16,4) = 1820 actions
        assert len(actions) == 1820
        
        # Each action should be a 4-tuple of unique indices
        for action in actions[:10]:  # Check first 10
            assert len(action) == 4
            assert len(set(action)) == 4
            assert all(0 <= i < 16 for i in action)
    
    def test_get_valid_actions_with_top_k(self, env, sample_puzzles):
        """Test that top_k limits number of actions."""
        env.reset(sample_puzzles[0])
        
        actions = env.get_valid_actions(top_k=10)
        
        assert len(actions) <= 10


class TestIntegration:
    """Integration tests for the full game loop."""
    
    def test_full_game_with_correct_guesses(self, env, sample_puzzles):
        """Test playing a full game with all correct guesses."""
        puzzle = sample_puzzles[0]
        state = env.reset(puzzle)
        
        # Solve each category in order
        for category in puzzle["categories"]:
            if env.is_done:
                break
            
            cat_words = category["words"]
            action_indices = []
            for word in cat_words:
                try:
                    idx = state["remaining_words"].index(word)
                    action_indices.append(idx)
                except ValueError:
                    continue
            
            if len(action_indices) == 4:
                action = tuple(action_indices)
                state, reward, done, info = env.step(action)
        
        # Should have solved all 4 categories
        assert env.num_solved_categories == 4
        assert env.is_done


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

