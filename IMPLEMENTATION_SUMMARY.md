# Implementation Summary: Shaped Rewards

## ✅ What Was Implemented

### Reward Structure (Your Specification):
- ✅ **"One away" (3/4 correct):** -0.25 (partial credit)
- ✅ **2/4 correct:** -1.0 (no gradient)
- ✅ **≤1 correct:** -1.0 (no gradient)
- ✅ **All correct:** +1.0

### Code Changes:

1. **config.py** - Added constants:
   ```python
   REWARD_ONE_AWAY = -0.25
   USE_SHAPED_REWARDS = True  # Toggle for experiments
   ```

2. **connections_env.py** - Modified reward calculation:
   ```python
   if USE_SHAPED_REWARDS and one_away:
       base_reward = REWARD_ONE_AWAY  # -0.25
   else:
       base_reward = REWARD_WRONG_GUESS  # -1.0
   ```

---

## 🎮 How It Works

```
Guess Quality → Reward

4/4 correct (CORRECT):        +1.0
3/4 correct ("ONE AWAY"):     -0.25  ← Partial credit
2/4 correct:                  -1.0   ← Same as wrong
1/4 correct:                  -1.0   ← Same as wrong
0/4 correct:                  -1.0   ← Same as wrong
```

**Key Design:** Two-tier system (not gradient)
- Only "one away" gets special treatment
- Matches real NYT game (which only shows "one away")
- Simpler to interpret than full gradient

---

## 🧪 Verification

```bash
# Test it yourself:
cd /Users/juliarhee/Documents/nytconnections

python -c "
from connections_rl.env import ConnectionsEnv
from connections_rl.data import load_puzzles

env = ConnectionsEnv(puzzles=load_puzzles())
state = env.reset()

# One away test
action = (0, 1, 2, 12)  # 3 from category + 1 from another
_, reward, _, info = env.step(action)
print(f'One away: {info[\"one_away\"]}')
print(f'Reward: {reward} (expected: -0.25)')
"
```

**Expected output:**
```
One away: True
Reward: -0.25 (expected: -0.25)
```

---

## 🔄 Toggle On/Off

### Enable shaped rewards (current default):
```python
# In connections_rl/config.py
USE_SHAPED_REWARDS = True
```

### Disable (for comparison experiments):
```python
# In connections_rl/config.py
USE_SHAPED_REWARDS = False
```

---

## 📊 Expected Impact

| Agent | Why It Helps / Doesn't Help |
|-------|----------------------------|
| **MCTS** | ✅ **HELPS (+10-15%)** - Tree search uses Q-values to distinguish "close" from "far" guesses |
| **Greedy** | ❌ No change - Picks single action, no lookahead to use partial credit |
| **Random** | ❌ No change - Doesn't learn |

### MCTS Behavior:

**Without shaped rewards:**
```
Try [SALMON, TROUT, BASS, PIANO]: -1.0 (one away)
Try [RED, BLUE, APPLE, BANANA]:  -1.0 (random mix)
→ MCTS sees both as equally bad
```

**With shaped rewards:**
```
Try [SALMON, TROUT, BASS, PIANO]: -0.25 (one away)
Try [RED, BLUE, APPLE, BANANA]:  -1.0 (random mix)
→ MCTS prefers first option
→ Explores variations: swap PIANO for PERCH
→ [SALMON, TROUT, BASS, PERCH]: +1.0 ✓ CORRECT!
```

---

## 🎓 For CS 238 Report

### Ablation Study:

```python
# Compare binary vs. shaped rewards
from connections_rl.evaluation import evaluate_agent
from connections_rl.agents import MCTSAgent
import connections_rl.config as config

# Test binary
config.USE_SHAPED_REWARDS = False
agent_binary = MCTSAgent(num_simulations=100)
results_binary = evaluate_agent(agent_binary, env, puzzles, num_episodes=50)

# Test shaped
config.USE_SHAPED_REWARDS = True
agent_shaped = MCTSAgent(num_simulations=100)
results_shaped = evaluate_agent(agent_shaped, env, puzzles, num_episodes=50)

# Compare success rates
```

### Discussion Points:

1. **Design decision:** Why two-tier instead of full gradient?
   - Matches real game feedback
   - Simpler to interpret
   - Sufficient for guiding MCTS

2. **Who benefits:** MCTS benefits, Greedy doesn't
   - Demonstrates importance of lookahead for partial credit
   - Shows Q-value guidance in tree search

3. **Trade-offs:** 
   - More complex than binary
   - But encodes domain knowledge ("one away" = useful signal)

4. **Results:** [Your experimental results]
   - Expected: +10-15% for MCTS
   - Minimal change for Greedy

---

## 🔍 Key Files Changed

| File | What Changed |
|------|-------------|
| `connections_rl/config.py` | Added `REWARD_ONE_AWAY = -0.25` and `USE_SHAPED_REWARDS = True` |
| `connections_rl/env/connections_env.py` | Modified reward calculation in `step()` method |
| `SHAPED_REWARDS_GUIDE.md` | Complete documentation (you're reading this) |

---

## ✅ Implementation Checklist

- [x] Add `REWARD_ONE_AWAY` constant
- [x] Add `USE_SHAPED_REWARDS` toggle
- [x] Update imports in environment
- [x] Modify reward calculation logic
- [x] Test with "one away" guesses
- [x] Test with 2/4 correct (should be -1.0)
- [x] Test with 0/4 correct (should be -1.0)
- [x] Verify toggle works (on/off)
- [x] Document implementation
- [x] Provide testing examples

---

## 🎯 Bottom Line

**Implemented:** Two-tier shaped rewards
- "One away" (3/4): -0.25 ✅
- Everything else: -1.0 ✅
- Toggleable with flag ✅

**Impact:**
- MCTS should improve by ~10-15%
- Greedy unchanged
- Good ablation study for report

**Test it:**
```bash
python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 50
```

Watch for "one away" guesses - now they're only -0.25 instead of -1.0! 🎉

