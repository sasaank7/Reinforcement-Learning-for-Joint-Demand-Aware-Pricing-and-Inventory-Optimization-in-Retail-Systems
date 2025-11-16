"""
Visualization utilities for RL agents and environments.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import pandas as pd

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class Visualizer:
    """Visualization class for RL training and evaluation."""

    def __init__(self, save_dir: str = "data/plots"):
        """
        Initialize visualizer.

        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def plot_training_curves(
        self,
        rewards: List[float],
        title: str = "Training Curve",
        window: int = 100,
        save_name: Optional[str] = None
    ):
        """
        Plot training reward curve with moving average.

        Args:
            rewards: List of episode rewards
            title: Plot title
            window: Moving average window size
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        episodes = np.arange(len(rewards))

        # Plot raw rewards
        ax.plot(episodes, rewards, alpha=0.3, label='Episode Reward', color='#2E86AB')

        # Plot moving average
        if len(rewards) >= window:
            moving_avg = pd.Series(rewards).rolling(window=window).mean()
            ax.plot(
                episodes, moving_avg,
                label=f'{window}-Episode Moving Average',
                linewidth=2,
                color='#A23B72'
            )

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Total Reward', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax

    def plot_epsilon_decay(
        self,
        epsilon_history: List[float],
        title: str = "Epsilon Decay",
        save_name: Optional[str] = None
    ):
        """
        Plot epsilon decay over training.

        Args:
            epsilon_history: List of epsilon values
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(12, 5))

        episodes = np.arange(len(epsilon_history))
        ax.plot(episodes, epsilon_history, linewidth=2, color='#F18F01')

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Epsilon', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax

    def plot_episode_trajectory(
        self,
        trajectory: Dict[str, List],
        title: str = "Episode Trajectory",
        save_name: Optional[str] = None
    ):
        """
        Plot inventory, price, and demand trajectory for an episode.

        Args:
            trajectory: Dictionary with 'inventory', 'price', 'demand', 'reward'
            title: Plot title
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        steps = np.arange(len(trajectory['inventory']))

        # Inventory
        axes[0, 0].plot(steps, trajectory['inventory'], linewidth=2, color='#2E86AB')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('Inventory Level')
        axes[0, 0].set_title('Inventory Over Time')
        axes[0, 0].grid(True, alpha=0.3)

        # Price
        axes[0, 1].plot(steps, trajectory['price'], linewidth=2, color='#A23B72')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Price ($)')
        axes[0, 1].set_title('Price Over Time')
        axes[0, 1].grid(True, alpha=0.3)

        # Demand
        axes[1, 0].plot(steps, trajectory['demand'], linewidth=2, color='#F18F01')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Demand')
        axes[1, 0].set_title('Demand Over Time')
        axes[1, 0].grid(True, alpha=0.3)

        # Reward
        axes[1, 1].plot(steps, trajectory['reward'], linewidth=2, color='#C73E1D')
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.3)
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_title('Reward Over Time')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, axes

    def plot_q_table_heatmap(
        self,
        q_table: np.ndarray,
        title: str = "Q-Table Heatmap",
        save_name: Optional[str] = None,
        max_states: int = 50
    ):
        """
        Plot Q-table as heatmap.

        Args:
            q_table: Q-table array (states x actions)
            title: Plot title
            save_name: Filename to save plot
            max_states: Maximum number of states to display
        """
        # Limit states for visualization
        display_table = q_table[:max_states, :]

        fig, ax = plt.subplots(figsize=(12, 8))

        sns.heatmap(
            display_table,
            cmap='coolwarm',
            center=0,
            annot=False,
            fmt='.2f',
            cbar_kws={'label': 'Q-Value'},
            ax=ax
        )

        ax.set_xlabel('Action', fontsize=12)
        ax.set_ylabel('State', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax

    def plot_action_distribution(
        self,
        actions: List[int],
        action_labels: Optional[List[str]] = None,
        title: str = "Action Distribution",
        save_name: Optional[str] = None
    ):
        """
        Plot distribution of actions taken.

        Args:
            actions: List of actions
            action_labels: Labels for actions
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        unique_actions, counts = np.unique(actions, return_counts=True)
        percentages = counts / len(actions) * 100

        bars = ax.bar(unique_actions, percentages, color='#2E86AB', alpha=0.7)

        # Add percentage labels on bars
        for bar, pct in zip(bars, percentages):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{pct:.1f}%',
                ha='center',
                va='bottom',
                fontsize=9
            )

        ax.set_xlabel('Action', fontsize=12)
        ax.set_ylabel('Percentage (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        if action_labels:
            ax.set_xticks(unique_actions)
            ax.set_xticklabels([action_labels[i] for i in unique_actions], rotation=45)

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax

    def plot_comparison(
        self,
        data_dict: Dict[str, List[float]],
        xlabel: str = "Episode",
        ylabel: str = "Reward",
        title: str = "Agent Comparison",
        window: int = 100,
        save_name: Optional[str] = None
    ):
        """
        Plot comparison of multiple agents.

        Args:
            data_dict: Dictionary {agent_name: rewards_list}
            xlabel: X-axis label
            ylabel: Y-axis label
            title: Plot title
            window: Moving average window
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(14, 7))

        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

        for i, (name, data) in enumerate(data_dict.items()):
            episodes = np.arange(len(data))
            color = colors[i % len(colors)]

            # Moving average
            if len(data) >= window:
                moving_avg = pd.Series(data).rolling(window=window).mean()
                ax.plot(
                    episodes, moving_avg,
                    label=f'{name} ({window}-ep avg)',
                    linewidth=2.5,
                    color=color
                )
            else:
                ax.plot(episodes, data, label=name, linewidth=2.5, color=color)

        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax

    def plot_metrics_dashboard(
        self,
        metrics: Dict[str, float],
        title: str = "Performance Metrics",
        save_name: Optional[str] = None
    ):
        """
        Plot dashboard of key metrics.

        Args:
            metrics: Dictionary of metric names and values
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())

        bars = ax.barh(metric_names, metric_values, color='#2E86AB', alpha=0.7)

        # Add value labels
        for bar, value in zip(bars, metric_values):
            width = bar.get_width()
            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2.,
                f'{value:.2f}',
                ha='left',
                va='center',
                fontsize=10,
                fontweight='bold'
            )

        ax.set_xlabel('Value', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax

    def plot_price_demand_relationship(
        self,
        prices: List[float],
        demands: List[float],
        title: str = "Price-Demand Relationship",
        save_name: Optional[str] = None
    ):
        """
        Plot scatter of price vs demand to show elasticity.

        Args:
            prices: List of prices
            demands: List of demands
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(prices, demands, alpha=0.5, s=50, color='#2E86AB')

        # Add trend line
        z = np.polyfit(prices, demands, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(prices), max(prices), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=2, label='Trend Line')

        ax.set_xlabel('Price ($)', fontsize=12)
        ax.set_ylabel('Demand', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        return fig, ax
