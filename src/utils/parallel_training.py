"""
Parallel training utilities for scalable RL training.

Supports:
- Multi-process training
- Hyperparameter grid search
- Distributed evaluation
"""

import multiprocessing as mp
from multiprocessing import Pool
from typing import Dict, List, Tuple, Callable, Any
import numpy as np
import logging
from pathlib import Path
from itertools import product
import json

logger = logging.getLogger(__name__)


class ParallelTrainer:
    """Parallel training manager for RL agents."""

    def __init__(self, n_processes: int = None):
        """
        Initialize parallel trainer.

        Args:
            n_processes: Number of parallel processes (default: CPU count)
        """
        self.n_processes = n_processes or mp.cpu_count()
        logger.info(f"ParallelTrainer initialized with {self.n_processes} processes")

    def train_multiple_seeds(
        self,
        train_fn: Callable,
        seeds: List[int],
        **kwargs
    ) -> List[Any]:
        """
        Train multiple agents with different random seeds in parallel.

        Args:
            train_fn: Training function that takes seed as first argument
            seeds: List of random seeds
            **kwargs: Additional arguments for train_fn

        Returns:
            List of trained agents
        """
        logger.info(f"Training {len(seeds)} agents in parallel...")

        # Create argument tuples
        args_list = [(seed, kwargs) for seed in seeds]

        # Parallel training
        with Pool(processes=self.n_processes) as pool:
            results = pool.starmap(self._train_wrapper, [(train_fn, args) for args in args_list])

        logger.info("Parallel training complete")
        return results

    @staticmethod
    def _train_wrapper(train_fn: Callable, args: Tuple) -> Any:
        """
        Wrapper for training function.

        Args:
            train_fn: Training function
            args: (seed, kwargs) tuple

        Returns:
            Training result
        """
        seed, kwargs = args
        return train_fn(seed=seed, **kwargs)

    def grid_search(
        self,
        train_fn: Callable,
        param_grid: Dict[str, List],
        metric_fn: Callable = None,
        save_dir: str = "data/grid_search"
    ) -> Tuple[Dict, List[Dict]]:
        """
        Perform parallel grid search over hyperparameters.

        Args:
            train_fn: Training function
            param_grid: Dictionary of parameter names to lists of values
            metric_fn: Function to evaluate trained agent (returns scalar)
            save_dir: Directory to save results

        Returns:
            (best_params, all_results)
        """
        logger.info("Starting grid search...")

        # Generate all parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))

        logger.info(f"Testing {len(param_combinations)} parameter combinations")

        # Create save directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        # Parallel grid search
        args_list = []
        for combo in param_combinations:
            params = dict(zip(param_names, combo))
            args_list.append((train_fn, metric_fn, params))

        with Pool(processes=self.n_processes) as pool:
            results = pool.starmap(self._grid_search_worker, args_list)

        # Find best parameters
        best_idx = np.argmax([r['metric'] for r in results])
        best_params = results[best_idx]['params']
        best_metric = results[best_idx]['metric']

        logger.info(f"Grid search complete. Best metric: {best_metric:.4f}")
        logger.info(f"Best parameters: {best_params}")

        # Save results
        with open(Path(save_dir) / "grid_search_results.json", 'w') as f:
            json.dump({
                'best_params': best_params,
                'best_metric': float(best_metric),
                'all_results': results
            }, f, indent=2)

        return best_params, results

    @staticmethod
    def _grid_search_worker(
        train_fn: Callable,
        metric_fn: Callable,
        params: Dict
    ) -> Dict:
        """
        Worker function for grid search.

        Args:
            train_fn: Training function
            metric_fn: Metric evaluation function
            params: Parameters for this run

        Returns:
            Results dictionary
        """
        try:
            # Train agent
            agent = train_fn(**params)

            # Evaluate
            if metric_fn is not None:
                metric = metric_fn(agent)
            else:
                metric = 0.0

            return {
                'params': params,
                'metric': metric,
                'success': True
            }

        except Exception as e:
            logger.error(f"Error in grid search worker: {e}")
            return {
                'params': params,
                'metric': -np.inf,
                'success': False,
                'error': str(e)
            }

    def parallel_evaluation(
        self,
        agent,
        env_fn: Callable,
        n_episodes: int = 100
    ) -> Dict[str, float]:
        """
        Evaluate agent in parallel across multiple episodes.

        Args:
            agent: Trained agent
            env_fn: Function that creates environment
            n_episodes: Number of evaluation episodes

        Returns:
            Evaluation metrics
        """
        logger.info(f"Running parallel evaluation ({n_episodes} episodes)...")

        # Split episodes across processes
        episodes_per_process = n_episodes // self.n_processes
        episode_splits = [episodes_per_process] * self.n_processes

        # Add remaining episodes
        remaining = n_episodes - (episodes_per_process * self.n_processes)
        for i in range(remaining):
            episode_splits[i] += 1

        # Parallel evaluation
        args_list = [(agent, env_fn, n_eps) for n_eps in episode_splits]

        with Pool(processes=self.n_processes) as pool:
            results = pool.starmap(self._evaluate_worker, args_list)

        # Aggregate results
        all_rewards = []
        all_profits = []
        all_stockouts = []

        for result in results:
            all_rewards.extend(result['rewards'])
            all_profits.extend(result['profits'])
            all_stockouts.extend(result['stockouts'])

        metrics = {
            'mean_reward': np.mean(all_rewards),
            'std_reward': np.std(all_rewards),
            'mean_profit': np.mean(all_profits),
            'std_profit': np.std(all_profits),
            'mean_stockouts': np.mean(all_stockouts),
            'n_episodes': n_episodes,
        }

        logger.info(f"Evaluation complete. Mean reward: {metrics['mean_reward']:.2f}")
        return metrics

    @staticmethod
    def _evaluate_worker(agent, env_fn, n_episodes: int) -> Dict:
        """
        Worker function for parallel evaluation.

        Args:
            agent: Agent to evaluate
            env_fn: Function to create environment
            n_episodes: Number of episodes

        Returns:
            Episode results
        """
        env = env_fn()
        rewards = []
        profits = []
        stockouts = []

        for _ in range(n_episodes):
            observation, _ = env.reset()
            done = False
            episode_reward = 0

            while not done:
                if hasattr(agent, 'select_action'):
                    action = agent.select_action(observation, training=False)
                else:
                    action, _ = agent.predict(observation, deterministic=True)

                observation, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                episode_reward += reward

            rewards.append(episode_reward)
            profits.append(env.total_revenue - env.total_cost)
            stockouts.append(env.stockouts)

        return {
            'rewards': rewards,
            'profits': profits,
            'stockouts': stockouts,
        }


class ExperimentManager:
    """Manage multiple experiments and track results."""

    def __init__(self, base_dir: str = "data/experiments"):
        """
        Initialize experiment manager.

        Args:
            base_dir: Base directory for experiment results
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_experiment(self, name: str, config: Dict) -> Path:
        """
        Create new experiment directory.

        Args:
            name: Experiment name
            config: Experiment configuration

        Returns:
            Experiment directory path
        """
        exp_dir = self.base_dir / name
        exp_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        with open(exp_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Created experiment: {name}")
        return exp_dir

    def save_results(
        self,
        experiment_name: str,
        results: Dict,
        filename: str = "results.json"
    ):
        """
        Save experiment results.

        Args:
            experiment_name: Name of experiment
            results: Results dictionary
            filename: Output filename
        """
        exp_dir = self.base_dir / experiment_name

        with open(exp_dir / filename, 'w') as f:
            # Convert numpy types
            serializable_results = {}
            for key, value in results.items():
                if isinstance(value, (np.integer, np.floating)):
                    serializable_results[key] = float(value)
                elif isinstance(value, np.ndarray):
                    serializable_results[key] = value.tolist()
                else:
                    serializable_results[key] = value

            json.dump(serializable_results, f, indent=2)

        logger.info(f"Saved results to {exp_dir / filename}")

    def load_experiment(self, experiment_name: str) -> Dict:
        """
        Load experiment configuration and results.

        Args:
            experiment_name: Name of experiment

        Returns:
            Experiment data
        """
        exp_dir = self.base_dir / experiment_name

        with open(exp_dir / "config.json", 'r') as f:
            config = json.load(f)

        results = {}
        if (exp_dir / "results.json").exists():
            with open(exp_dir / "results.json", 'r') as f:
                results = json.load(f)

        return {
            'config': config,
            'results': results,
            'path': str(exp_dir)
        }

    def list_experiments(self) -> List[str]:
        """
        List all experiments.

        Returns:
            List of experiment names
        """
        experiments = [d.name for d in self.base_dir.iterdir() if d.is_dir()]
        return sorted(experiments)

    def compare_experiments(
        self,
        experiment_names: List[str],
        metric_key: str = 'mean_reward'
    ) -> pd.DataFrame:
        """
        Compare multiple experiments.

        Args:
            experiment_names: List of experiment names
            metric_key: Metric to compare

        Returns:
            Comparison DataFrame
        """
        import pandas as pd

        comparison_data = []

        for name in experiment_names:
            try:
                exp_data = self.load_experiment(name)
                metric_value = exp_data['results'].get(metric_key, None)

                comparison_data.append({
                    'experiment': name,
                    'metric': metric_value,
                    **exp_data['config']
                })
            except Exception as e:
                logger.warning(f"Could not load experiment {name}: {e}")

        return pd.DataFrame(comparison_data)
