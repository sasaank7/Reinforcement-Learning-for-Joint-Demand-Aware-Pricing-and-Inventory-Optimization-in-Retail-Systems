#!/usr/bin/env python3
"""
Quick start script to verify installation and run a demo.

This script:
1. Verifies all dependencies are installed
2. Creates a simple environment
3. Trains a Q-Learning agent for a few episodes
4. Displays results
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

print("=" * 60)
print("RL Inventory & Pricing System - Quick Start")
print("=" * 60)

# Check dependencies
print("\n1. Checking dependencies...")
try:
    import numpy as np
    import gymnasium
    import matplotlib.pyplot as plt
    from environments.retail_environment import RetailEnvironment
    from agents.qlearning_agent import QLearningAgent
    print("✓ All dependencies installed!")
except ImportError as e:
    print(f"✗ Missing dependency: {e}")
    print("Please run: pip install -r requirements.txt")
    sys.exit(1)

# Create environment
print("\n2. Creating retail environment...")
env = RetailEnvironment(
    max_inventory=100,
    initial_inventory=50,
    base_price=10.0,
    base_demand=20,
    episode_length=30,  # Shorter for quick demo
    seed=42
)
print(f"✓ Environment created!")
print(f"  - State space: {env.observation_space}")
print(f"  - Action space: {env.action_space.n} discrete actions")

# Create agent
print("\n3. Creating Q-Learning agent...")
agent = QLearningAgent(
    n_actions=env.action_space.n,
    inventory_buckets=[0, 20, 40, 60, 80, 100],
    price_levels=3,
    demand_buckets=[0, 10, 20, 30],
    learning_rate=0.1,
    discount_factor=0.95
)
print(f"✓ Agent created!")
print(f"  - State space size: {agent.n_states}")
print(f"  - Action space size: {agent.n_actions}")

# Train agent
print("\n4. Training agent (1000 episodes)...")
num_episodes = 1000
for episode in range(num_episodes):
    agent.train_episode(env)

    if (episode + 1) % 200 == 0:
        recent_avg = np.mean(agent.episode_rewards[-100:])
        print(f"  Episode {episode + 1}: Avg Reward = {recent_avg:.2f}, Epsilon = {agent.epsilon:.4f}")

print("✓ Training complete!")

# Evaluate agent
print("\n5. Evaluating trained agent (10 episodes)...")
eval_rewards = []
eval_profits = []

for _ in range(10):
    observation, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:
        action = agent.select_action(observation, training=False)
        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

    eval_rewards.append(episode_reward)
    eval_profits.append(env.total_revenue - env.total_cost)

print("✓ Evaluation complete!")
print(f"  - Mean Reward: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
print(f"  - Mean Profit: ${np.mean(eval_profits):.2f}")

# Show example episode
print("\n6. Running example episode...")
observation, _ = env.reset()
done = False
step = 0

print("\n  Step | Inventory | Price  | Demand | Reward")
print("  " + "-" * 50)

while not done and step < 10:  # Show first 10 steps
    action = agent.select_action(observation, training=False)
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    print(f"  {step:4d} | {info['inventory']:9d} | ${info['price']:5.2f} | {info['demand']:6d} | {reward:6.2f}")
    step += 1

print("  ...")
print(f"\n  Total profit: ${env.total_revenue - env.total_cost:.2f}")
print(f"  Stockouts: {env.stockouts}")

# Next steps
print("\n" + "=" * 60)
print("SUCCESS! Your installation is working correctly!")
print("=" * 60)
print("\nNext steps:")
print("  1. Train Q-Learning:  python src/agents/train_qlearning.py")
print("  2. Train DQN:         python src/agents/train_dqn.py")
print("  3. Launch UI:         streamlit run app.py")
print("  4. Try notebook:      jupyter notebook notebooks/demo.ipynb")
print("\nFor more information, see README.md")
print("=" * 60)
