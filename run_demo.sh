#!/bin/bash
# Demo script for NYT Connections RL Project

echo "=========================================="
echo "NYT Connections Demo"
echo "=========================================="
echo ""
echo "Choose a demo mode:"
echo "1. Watch Greedy Agent play (recommended first)"
echo "2. Watch MCTS Agent play (slower but smarter)"
echo "3. Play manually with agent suggestions"
echo "4. Quick evaluation (no interaction)"
echo ""
echo "Or run directly with:"
echo "  python -m connections_rl.cli.play_cli --mode watch --agent greedy"
echo "  python -m connections_rl.cli.play_cli --mode watch --agent mcts --mcts-sims 50"
echo "  python -m connections_rl.cli.play_cli --mode play --agent greedy"
echo "  python -m connections_rl.cli.play_cli --mode eval --agent greedy"

