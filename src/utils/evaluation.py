"""
Evaluation utilities for comparing agents and baseline policies.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class BaselinePolicy:
    """Baseline policies for comparison."""

    @staticmethod
    def fixed_policy(observation: np.ndarray, env) -> int:
        """
        Fixed price and reorder policy.
        Always maintains medium price and reorders when inventory is low.

        Args:
            observation: Current state
            env: Environment instance

        Returns:
            Action
        """
        inventory, _, _ = observation

        # Price: maintain (index 1 in price_actions)
        # Reorder: based on inventory level
        if inventory < 30:
            reorder_idx = 3  # Large reorder
        elif inventory < 50:
            reorder_idx = 2  # Medium reorder
        else:
            reorder_idx = 0  # No reorder

        # Combine into action
        price_idx = 1  # Maintain price
        action = price_idx * env.n_reorder_actions + reorder_idx

        return action

    @staticmethod
    def inventory_based_policy(observation: np.ndarray, env) -> int:
        """
        Inventory-based policy: lower price when inventory is high.

        Args:
            observation: Current state
            env: Environment instance

        Returns:
            Action
        """
        inventory, _, current_price = observation

        # Price decision based on inventory
        if inventory > 70:
            price_idx = 0  # Decrease price
        elif inventory < 30:
            price_idx = 2  # Increase price
        else:
            price_idx = 1  # Maintain price

        # Reorder decision
        target_inventory = 50
        deficit = target_inventory - inventory

        if deficit > 30:
            reorder_idx = 3  # Large
        elif deficit > 15:
            reorder_idx = 2  # Medium
        elif deficit > 5:
            reorder_idx = 1  # Small
        else:
            reorder_idx = 0  # None

        action = price_idx * env.n_reorder_actions + reorder_idx
        return action

    @staticmethod
    def demand_based_policy(observation: np.ndarray, env) -> int:
        """
        Demand-responsive policy: adjust based on recent demand.

        Args:
            observation: Current state
            env: Environment instance

        Returns:
            Action
        """
        inventory, last_demand, _ = observation

        # Price decision based on demand
        if last_demand > 25:
            price_idx = 2  # Increase price (high demand)
        elif last_demand < 15:
            price_idx = 0  # Decrease price (low demand)
        else:
            price_idx = 1  # Maintain

        # Reorder based on demand and inventory
        if inventory < last_demand * 2:
            reorder_idx = 3  # Large
        elif inventory < last_demand * 3:
            reorder_idx = 2  # Medium
        else:
            reorder_idx = 0  # None

        action = price_idx * env.n_reorder_actions + reorder_idx
        return action


class Evaluator:
    """Evaluation class for comparing agents and policies."""

    def __init__(self, env, n_episodes: int = 100):
        """
        Initialize evaluator.

        Args:
            env: Environment instance
            n_episodes: Number of evaluation episodes
        """
        self.env = env
        self.n_episodes = n_episodes

    def evaluate_agent(
        self,
        agent,
        deterministic: bool = True,
        record_trajectory: bool = False
    ) -> Dict:
        """
        Evaluate an RL agent.

        Args:
            agent: Agent instance (Q-Learning or DQN)
            deterministic: Use deterministic policy
            record_trajectory: Whether to record full trajectory

        Returns:
            Evaluation metrics and optional trajectory
        """
        rewards = []
        profits = []
        revenues = []
        costs = []
        stockouts_list = []
        orders_list = []

        trajectories = [] if record_trajectory else None

        for episode in range(self.n_episodes):
            observation, _ = self.env.reset()
            done = False
            episode_reward = 0

            if record_trajectory:
                trajectory = {
                    'inventory': [],
                    'price': [],
                    'demand': [],
                    'reward': [],
                    'actions': []
                }

            while not done:
                # Get action from agent
                if hasattr(agent, 'select_action'):
                    # Q-Learning agent
                    action = agent.select_action(observation, training=False)
                else:
                    # DQN agent (Stable-Baselines3)
                    action, _ = agent.predict(observation, deterministic=deterministic)

                observation, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                episode_reward += reward

                if record_trajectory:
                    trajectory['inventory'].append(info['inventory'])
                    trajectory['price'].append(info['price'])
                    trajectory['demand'].append(info['demand'])
                    trajectory['reward'].append(reward)
                    trajectory['actions'].append(action)

            rewards.append(episode_reward)
            profits.append(self.env.total_revenue - self.env.total_cost)
            revenues.append(self.env.total_revenue)
            costs.append(self.env.total_cost)
            stockouts_list.append(self.env.stockouts)
            orders_list.append(self.env.total_orders)

            if record_trajectory:
                trajectories.append(trajectory)

        results = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_profit': np.mean(profits),
            'std_profit': np.std(profits),
            'mean_revenue': np.mean(revenues),
            'mean_cost': np.mean(costs),
            'mean_stockouts': np.mean(stockouts_list),
            'mean_orders': np.mean(orders_list),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
        }

        if record_trajectory:
            results['trajectories'] = trajectories

        return results

    def evaluate_baseline(
        self,
        policy_fn,
        policy_name: str = "Baseline"
    ) -> Dict:
        """
        Evaluate a baseline policy.

        Args:
            policy_fn: Policy function
            policy_name: Name of the policy

        Returns:
            Evaluation metrics
        """
        rewards = []
        profits = []
        revenues = []
        costs = []
        stockouts_list = []
        orders_list = []

        for episode in range(self.n_episodes):
            observation, _ = self.env.reset()
            done = False
            episode_reward = 0

            while not done:
                action = policy_fn(observation, self.env)
                observation, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                episode_reward += reward

            rewards.append(episode_reward)
            profits.append(self.env.total_revenue - self.env.total_cost)
            revenues.append(self.env.total_revenue)
            costs.append(self.env.total_cost)
            stockouts_list.append(self.env.stockouts)
            orders_list.append(self.env.total_orders)

        results = {
            'policy_name': policy_name,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_profit': np.mean(profits),
            'std_profit': np.std(profits),
            'mean_revenue': np.mean(revenues),
            'mean_cost': np.mean(costs),
            'mean_stockouts': np.mean(stockouts_list),
            'mean_orders': np.mean(orders_list),
        }

        return results

    def compare_agents(
        self,
        agents_dict: Dict,
        include_baselines: bool = True
    ) -> Dict:
        """
        Compare multiple agents and baselines.

        Args:
            agents_dict: Dictionary {name: agent}
            include_baselines: Whether to include baseline policies

        Returns:
            Comparison results
        """
        results = {}

        logger.info("Evaluating agents...")
        for name, agent in agents_dict.items():
            logger.info(f"Evaluating {name}...")
            results[name] = self.evaluate_agent(agent)

        if include_baselines:
            logger.info("Evaluating baseline policies...")

            results['Fixed Policy'] = self.evaluate_baseline(
                BaselinePolicy.fixed_policy,
                "Fixed Policy"
            )

            results['Inventory-Based'] = self.evaluate_baseline(
                BaselinePolicy.inventory_based_policy,
                "Inventory-Based"
            )

            results['Demand-Based'] = self.evaluate_baseline(
                BaselinePolicy.demand_based_policy,
                "Demand-Based"
            )

        return results

    def generate_report(
        self,
        comparison_results: Dict,
        save_path: Optional[str] = None
    ) -> str:
        """
        Generate comparison report.

        Args:
            comparison_results: Results from compare_agents
            save_path: Path to save report

        Returns:
            Report string
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("AGENT COMPARISON REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")

        # Create table
        headers = ["Agent", "Mean Reward", "Mean Profit", "Stockouts", "Orders"]
        report_lines.append(f"{'Agent':<20} {'Mean Reward':>15} {'Mean Profit':>15} {'Stockouts':>12} {'Orders':>10}")
        report_lines.append("-" * 80)

        for name, metrics in comparison_results.items():
            report_lines.append(
                f"{name:<20} "
                f"{metrics['mean_reward']:>15.2f} "
                f"{metrics['mean_profit']:>15.2f} "
                f"{metrics['mean_stockouts']:>12.2f} "
                f"{metrics['mean_orders']:>10.2f}"
            )

        report_lines.append("")
        report_lines.append("=" * 80)

        # Find best agent
        best_agent = max(
            comparison_results.items(),
            key=lambda x: x[1]['mean_profit']
        )
        report_lines.append(f"Best Agent (by profit): {best_agent[0]}")
        report_lines.append(f"Best Mean Profit: ${best_agent[1]['mean_profit']:.2f}")
        report_lines.append("")

        report = "\n".join(report_lines)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(report)

            # Also save JSON
            json_path = Path(save_path).with_suffix('.json')
            with open(json_path, 'w') as f:
                # Convert numpy types to native Python types
                json_results = {}
                for name, metrics in comparison_results.items():
                    json_results[name] = {
                        k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                        for k, v in metrics.items()
                    }
                json.dump(json_results, f, indent=2)

        return report
