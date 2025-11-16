"""
Training script for Q-Learning agent.
"""

import sys
from pathlib import Path
import numpy as np
import logging
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from environments.retail_environment import RetailEnvironment
from agents.qlearning_agent import QLearningAgent
from utils.config_loader import get_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_qlearning(
    num_episodes: int = 50000,
    eval_freq: int = 5000,
    save_freq: int = 10000,
    config_path: str = None
):
    """
    Train Q-Learning agent.

    Args:
        num_episodes: Number of training episodes
        eval_freq: Evaluation frequency
        save_freq: Model save frequency
        config_path: Path to config file
    """
    # Load configuration
    config = get_config(config_path)
    env_config = config.env_config
    ql_config = config.qlearning_config
    train_config = config.training_config

    # Create environment
    env = RetailEnvironment(
        max_inventory=env_config['max_inventory'],
        initial_inventory=env_config['initial_inventory'],
        max_price=env_config['max_price'],
        min_price=env_config['min_price'],
        base_price=env_config['base_price'],
        base_demand=env_config['base_demand'],
        demand_noise_std=env_config['demand_noise_std'],
        holding_cost_per_unit=env_config['holding_cost_per_unit'],
        stockout_penalty_per_unit=env_config['stockout_penalty_per_unit'],
        fixed_order_cost=env_config['fixed_order_cost'],
        variable_order_cost=env_config['variable_order_cost'],
        episode_length=env_config['episode_length'],
        seed=train_config['seed'],
    )

    logger.info(f"Environment created: {env.action_space.n} actions")

    # Create agent
    agent = QLearningAgent(
        n_actions=env.action_space.n,
        inventory_buckets=ql_config['inventory_buckets'],
        price_levels=ql_config['price_levels'],
        demand_buckets=ql_config['demand_buckets'],
        learning_rate=ql_config['learning_rate'],
        discount_factor=ql_config['discount_factor'],
        epsilon_start=ql_config['epsilon_start'],
        epsilon_end=ql_config['epsilon_end'],
        epsilon_decay=ql_config['epsilon_decay'],
        min_price=env_config['min_price'],
        max_price=env_config['max_price'],
        base_price=env_config['base_price'],
    )

    logger.info("Starting training...")

    # Training loop
    best_mean_reward = -np.inf
    eval_rewards = []

    for episode in tqdm(range(num_episodes), desc="Training"):
        # Train one episode
        metrics = agent.train_episode(env)

        # Log progress
        if (episode + 1) % train_config['log_interval'] == 0:
            recent_rewards = agent.episode_rewards[-100:]
            mean_reward = np.mean(recent_rewards)
            logger.info(
                f"Episode {episode + 1}/{num_episodes} | "
                f"Mean Reward (100 eps): {mean_reward:.2f} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

        # Evaluate
        if (episode + 1) % eval_freq == 0:
            eval_metrics = agent.evaluate(env, n_episodes=10)
            eval_rewards.append(eval_metrics['mean_reward'])

            logger.info(
                f"Evaluation at episode {episode + 1}: "
                f"Mean Reward: {eval_metrics['mean_reward']:.2f} ± "
                f"{eval_metrics['std_reward']:.2f} | "
                f"Mean Profit: {eval_metrics['mean_profit']:.2f} | "
                f"Mean Stockouts: {eval_metrics['mean_stockouts']:.2f}"
            )

            # Save best model
            if eval_metrics['mean_reward'] > best_mean_reward:
                best_mean_reward = eval_metrics['mean_reward']
                save_path = Path("models/qlearning/best_model.pkl")
                agent.save(str(save_path))
                logger.info(f"New best model saved! Reward: {best_mean_reward:.2f}")

        # Periodic save
        if (episode + 1) % save_freq == 0:
            save_path = Path(f"models/qlearning/checkpoint_{episode + 1}.pkl")
            agent.save(str(save_path))

    # Save final model
    final_path = Path("models/qlearning/final_model.pkl")
    agent.save(str(final_path))

    logger.info("Training complete!")

    # Final evaluation
    final_metrics = agent.evaluate(env, n_episodes=100)
    logger.info("\n" + "=" * 60)
    logger.info("FINAL EVALUATION (100 episodes):")
    logger.info(f"Mean Reward: {final_metrics['mean_reward']:.2f} ± {final_metrics['std_reward']:.2f}")
    logger.info(f"Mean Profit: {final_metrics['mean_profit']:.2f}")
    logger.info(f"Mean Stockouts: {final_metrics['mean_stockouts']:.2f}")
    logger.info("=" * 60)

    return agent, env


if __name__ == "__main__":
    train_qlearning()
