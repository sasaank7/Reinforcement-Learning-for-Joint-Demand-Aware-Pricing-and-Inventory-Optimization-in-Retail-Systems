"""
Q-Learning Agent for Tabular Reinforcement Learning.

This agent uses a Q-table to learn optimal pricing and inventory decisions
for discrete state spaces.
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class QLearningAgent:
    """
    Tabular Q-Learning Agent with epsilon-greedy exploration.

    Uses discrete state buckets to manage continuous state variables.
    """

    def __init__(
        self,
        n_actions: int,
        inventory_buckets: List[int],
        price_levels: int = 3,
        demand_buckets: List[int] = None,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9995,
        min_price: float = 5.0,
        max_price: float = 15.0,
        base_price: float = 10.0,
    ):
        """
        Initialize Q-Learning agent.

        Args:
            n_actions: Total number of discrete actions
            inventory_buckets: Bucket edges for inventory discretization
            price_levels: Number of price levels (low, medium, high)
            demand_buckets: Bucket edges for demand discretization
            learning_rate: Learning rate (alpha)
            discount_factor: Discount factor (gamma)
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Epsilon decay rate per episode
            min_price: Minimum price
            max_price: Maximum price
            base_price: Base price
        """
        self.n_actions = n_actions
        self.inventory_buckets = np.array(inventory_buckets)
        self.price_levels = price_levels
        self.demand_buckets = np.array(demand_buckets or [0, 10, 20, 30, 40])

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.min_price = min_price
        self.max_price = max_price
        self.base_price = base_price

        # Price level boundaries
        self.price_boundaries = np.linspace(min_price, max_price, price_levels + 1)

        # Calculate state space size
        self.n_inventory_states = len(self.inventory_buckets)
        self.n_demand_states = len(self.demand_buckets)
        self.n_states = (
            self.n_inventory_states * self.price_levels * self.n_demand_states
        )

        # Initialize Q-table
        self.q_table = np.zeros((self.n_states, self.n_actions))

        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.epsilon_history = []

        logger.info(f"Initialized Q-Learning Agent")
        logger.info(f"State space size: {self.n_states}")
        logger.info(f"Action space size: {self.n_actions}")

    def _discretize_inventory(self, inventory: float) -> int:
        """
        Discretize inventory into buckets.

        Args:
            inventory: Continuous inventory value

        Returns:
            Bucket index
        """
        idx = np.digitize(inventory, self.inventory_buckets[1:])
        return min(idx, self.n_inventory_states - 1)

    def _discretize_price(self, price: float) -> int:
        """
        Discretize price into levels.

        Args:
            price: Continuous price value

        Returns:
            Price level index (0=low, 1=medium, 2=high)
        """
        idx = np.digitize(price, self.price_boundaries[1:-1])
        return min(idx, self.price_levels - 1)

    def _discretize_demand(self, demand: float) -> int:
        """
        Discretize demand into buckets.

        Args:
            demand: Continuous demand value

        Returns:
            Bucket index
        """
        idx = np.digitize(demand, self.demand_buckets[1:])
        return min(idx, self.n_demand_states - 1)

    def _get_state_index(self, observation: np.ndarray) -> int:
        """
        Convert continuous observation to discrete state index.

        Args:
            observation: [inventory, last_demand, current_price]

        Returns:
            Discrete state index
        """
        inventory, demand, price = observation

        inv_idx = self._discretize_inventory(inventory)
        price_idx = self._discretize_price(price)
        demand_idx = self._discretize_demand(demand)

        # Combine into single state index
        state_idx = (
            inv_idx * (self.price_levels * self.n_demand_states)
            + price_idx * self.n_demand_states
            + demand_idx
        )

        return state_idx

    def select_action(self, observation: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            observation: Current state observation
            training: Whether in training mode (enables exploration)

        Returns:
            Selected action
        """
        state_idx = self._get_state_index(observation)

        # Epsilon-greedy exploration
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.n_actions)
        else:
            # Greedy action
            return int(np.argmax(self.q_table[state_idx]))

    def update(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool
    ) -> float:
        """
        Update Q-table using Q-learning update rule.

        Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]

        Args:
            observation: Current state
            action: Action taken
            reward: Reward received
            next_observation: Next state
            done: Whether episode is done

        Returns:
            TD error
        """
        state_idx = self._get_state_index(observation)
        next_state_idx = self._get_state_index(next_observation)

        # Current Q-value
        current_q = self.q_table[state_idx, action]

        # Target Q-value
        if done:
            target_q = reward
        else:
            max_next_q = np.max(self.q_table[next_state_idx])
            target_q = reward + self.discount_factor * max_next_q

        # TD error
        td_error = target_q - current_q

        # Update Q-value
        self.q_table[state_idx, action] += self.learning_rate * td_error

        return td_error

    def decay_epsilon(self):
        """Decay epsilon for exploration."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)

    def train_episode(self, env) -> Dict[str, float]:
        """
        Train for one episode.

        Args:
            env: Gym environment

        Returns:
            Episode metrics
        """
        observation, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done:
            # Select action
            action = self.select_action(observation, training=True)

            # Take step
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Update Q-table
            self.update(observation, action, reward, next_observation, done)

            observation = next_observation
            total_reward += reward
            steps += 1

        # Decay epsilon
        self.decay_epsilon()

        # Record metrics
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(steps)

        return {
            'total_reward': total_reward,
            'steps': steps,
            'epsilon': self.epsilon,
        }

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """
        Evaluate agent performance without exploration.

        Args:
            env: Gym environment
            n_episodes: Number of evaluation episodes

        Returns:
            Evaluation metrics
        """
        rewards = []
        stockouts_list = []
        profits = []

        for _ in range(n_episodes):
            observation, _ = env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self.select_action(observation, training=False)
                observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward

            rewards.append(total_reward)
            stockouts_list.append(env.stockouts)
            profits.append(env.total_revenue - env.total_cost)

        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_profit': np.mean(profits),
            'mean_stockouts': np.mean(stockouts_list),
        }

    def save(self, filepath: str):
        """
        Save Q-table and agent parameters.

        Args:
            filepath: Path to save file
        """
        save_dict = {
            'q_table': self.q_table,
            'epsilon': self.epsilon,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'epsilon_history': self.epsilon_history,
            'config': {
                'n_actions': self.n_actions,
                'inventory_buckets': self.inventory_buckets.tolist(),
                'price_levels': self.price_levels,
                'demand_buckets': self.demand_buckets.tolist(),
                'learning_rate': self.learning_rate,
                'discount_factor': self.discount_factor,
                'epsilon_end': self.epsilon_end,
                'epsilon_decay': self.epsilon_decay,
                'min_price': self.min_price,
                'max_price': self.max_price,
                'base_price': self.base_price,
            }
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(save_dict, f)

        logger.info(f"Agent saved to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'QLearningAgent':
        """
        Load Q-table and agent parameters.

        Args:
            filepath: Path to saved file

        Returns:
            Loaded agent
        """
        with open(filepath, 'rb') as f:
            save_dict = pickle.load(f)

        config = save_dict['config']
        agent = cls(**config)

        agent.q_table = save_dict['q_table']
        agent.epsilon = save_dict['epsilon']
        agent.episode_rewards = save_dict['episode_rewards']
        agent.episode_lengths = save_dict['episode_lengths']
        agent.epsilon_history = save_dict['epsilon_history']

        logger.info(f"Agent loaded from {filepath}")
        return agent

    def get_policy_summary(self) -> Dict[str, np.ndarray]:
        """
        Get summary of learned policy.

        Returns:
            Dictionary with policy statistics
        """
        # Get greedy actions for all states
        greedy_actions = np.argmax(self.q_table, axis=1)

        # Get Q-value statistics
        max_q_values = np.max(self.q_table, axis=1)
        mean_q_values = np.mean(self.q_table, axis=1)

        return {
            'greedy_actions': greedy_actions,
            'max_q_values': max_q_values,
            'mean_q_values': mean_q_values,
            'q_table_mean': np.mean(self.q_table),
            'q_table_std': np.std(self.q_table),
        }
