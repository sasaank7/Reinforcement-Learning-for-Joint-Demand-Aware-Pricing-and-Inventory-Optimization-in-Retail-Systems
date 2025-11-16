"""
Training script for DQN agent using Stable-Baselines3.
"""

import sys
from pathlib import Path
import numpy as np
import logging
from typing import Dict

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environments.retail_environment import RetailEnvironment
from utils.config_loader import get_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CustomLoggingCallback:
    """Custom callback for additional logging."""

    def __init__(self, log_freq: int = 1000):
        self.log_freq = log_freq
        self.n_calls = 0

    def __call__(self, locals_dict, globals_dict):
        self.n_calls += 1
        if self.n_calls % self.log_freq == 0:
            logger.info(f"Training steps: {self.n_calls}")
        return True


def make_env(env_config: Dict, seed: int = None):
    """
    Create and wrap environment.

    Args:
        env_config: Environment configuration
        seed: Random seed

    Returns:
        Wrapped environment
    """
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
        seed=seed,
    )
    return Monitor(env)


def train_dqn(config_path: str = None):
    """
    Train DQN agent.

    Args:
        config_path: Path to config file
    """
    # Load configuration
    config = get_config(config_path)
    env_config = config.env_config
    dqn_config = config.dqn_config
    train_config = config.training_config

    # Create directories
    model_dir = Path("models/dqn")
    log_dir = Path("logs/dqn")
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Creating training environment...")

    # Create training environment
    train_env = DummyVecEnv([
        lambda: make_env(env_config, seed=train_config['seed'])
    ])

    # Create evaluation environment
    eval_env = DummyVecEnv([
        lambda: make_env(env_config, seed=train_config['seed'] + 100)
    ])

    logger.info("Initializing DQN agent...")

    # Create DQN model
    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=dqn_config['learning_rate'],
        buffer_size=dqn_config['buffer_size'],
        learning_starts=dqn_config['learning_starts'],
        batch_size=dqn_config['batch_size'],
        tau=dqn_config['tau'],
        gamma=dqn_config['gamma'],
        train_freq=dqn_config['train_freq'],
        gradient_steps=dqn_config['gradient_steps'],
        target_update_interval=dqn_config['target_update_interval'],
        exploration_fraction=dqn_config['exploration_fraction'],
        exploration_initial_eps=dqn_config['exploration_initial_eps'],
        exploration_final_eps=dqn_config['exploration_final_eps'],
        policy_kwargs=dict(
            net_arch=dqn_config['hidden_layers']
        ),
        verbose=train_config['verbose'],
        seed=train_config['seed'],
        tensorboard_log=str(log_dir),
    )

    logger.info(f"DQN Model initialized with policy network: {dqn_config['hidden_layers']}")

    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best_model"),
        log_path=str(log_dir / "eval"),
        eval_freq=dqn_config['eval_freq'],
        n_eval_episodes=dqn_config['n_eval_episodes'],
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=train_config['save_freq'],
        save_path=str(model_dir / "checkpoints"),
        name_prefix="dqn_model",
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])

    logger.info("Starting training...")
    logger.info(f"Total timesteps: {dqn_config['total_timesteps']}")

    # Train the agent
    model.learn(
        total_timesteps=dqn_config['total_timesteps'],
        callback=callbacks,
        log_interval=train_config['log_interval'],
        progress_bar=True,
    )

    # Save final model
    final_path = model_dir / "final_model"
    model.save(str(final_path))
    logger.info(f"Final model saved to {final_path}")

    logger.info("Training complete!")

    # Final evaluation
    logger.info("\nRunning final evaluation...")
    evaluate_dqn_model(model, eval_env, n_episodes=100)

    return model, train_env, eval_env


def evaluate_dqn_model(model, env, n_episodes: int = 10):
    """
    Evaluate DQN model.

    Args:
        model: Trained DQN model
        env: Evaluation environment
        n_episodes: Number of evaluation episodes
    """
    rewards = []
    profits = []
    stockouts_list = []

    for episode in range(n_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += reward[0]

        # Get environment stats
        base_env = env.envs[0].env
        rewards.append(episode_reward)
        profits.append(base_env.total_revenue - base_env.total_cost)
        stockouts_list.append(base_env.stockouts)

    logger.info("\n" + "=" * 60)
    logger.info(f"EVALUATION ({n_episodes} episodes):")
    logger.info(f"Mean Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    logger.info(f"Mean Profit: {np.mean(profits):.2f}")
    logger.info(f"Mean Stockouts: {np.mean(stockouts_list):.2f}")
    logger.info("=" * 60)

    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_profit': np.mean(profits),
        'mean_stockouts': np.mean(stockouts_list),
    }


if __name__ == "__main__":
    train_dqn()
