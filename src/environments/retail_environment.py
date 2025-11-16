"""
Retail Environment for Joint Inventory Management and Dynamic Pricing.

This environment simulates a retail system where an agent must make decisions about:
1. Pricing: Set product price to maximize revenue while managing demand
2. Inventory: Reorder products to avoid stockouts while minimizing holding costs
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Dict, Tuple, Optional, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RetailEnvironment(gym.Env):
    """
    Custom Environment for Retail Inventory + Dynamic Pricing.

    State Space:
        - Current inventory level
        - Last period demand
        - Current price level

    Action Space:
        Discrete actions combining pricing and reordering decisions
        - Price: decrease (-1), maintain (0), or increase (+1)
        - Reorder: 0, small, medium, or large quantities

    Reward:
        Revenue - Holding Cost - Order Cost - Stockout Penalty
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        max_inventory: int = 100,
        initial_inventory: int = 50,
        max_price: float = 15.0,
        min_price: float = 5.0,
        base_price: float = 10.0,
        base_demand: float = 20.0,
        demand_noise_std: float = 3.0,
        holding_cost_per_unit: float = 0.5,
        stockout_penalty_per_unit: float = 5.0,
        fixed_order_cost: float = 10.0,
        variable_order_cost: float = 2.0,
        episode_length: int = 90,
        price_actions: list = None,
        reorder_actions: list = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize the retail environment.

        Args:
            max_inventory: Maximum inventory capacity
            initial_inventory: Starting inventory level
            max_price: Maximum product price
            min_price: Minimum product price
            base_price: Base/default price
            base_demand: Base demand level
            demand_noise_std: Standard deviation of demand noise
            holding_cost_per_unit: Cost to hold one unit for one period
            stockout_penalty_per_unit: Penalty for each unit of unmet demand
            fixed_order_cost: Fixed cost per order
            variable_order_cost: Variable cost per unit ordered
            episode_length: Number of time steps per episode
            price_actions: List of price changes [-1, 0, 1]
            reorder_actions: List of reorder quantities
            seed: Random seed
        """
        super().__init__()

        # Environment parameters
        self.max_inventory = max_inventory
        self.initial_inventory = initial_inventory
        self.max_price = max_price
        self.min_price = min_price
        self.base_price = base_price
        self.base_demand = base_demand
        self.demand_noise_std = demand_noise_std
        self.holding_cost_per_unit = holding_cost_per_unit
        self.stockout_penalty_per_unit = stockout_penalty_per_unit
        self.fixed_order_cost = fixed_order_cost
        self.variable_order_cost = variable_order_cost
        self.episode_length = episode_length

        # Action components
        self.price_actions = price_actions or [-1, 0, 1]
        self.reorder_actions = reorder_actions or [0, 10, 20, 40]

        # Create combined action space
        self.n_price_actions = len(self.price_actions)
        self.n_reorder_actions = len(self.reorder_actions)
        self.action_space = spaces.Discrete(
            self.n_price_actions * self.n_reorder_actions
        )

        # Observation space: [inventory, last_demand, current_price]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, self.min_price]),
            high=np.array([self.max_inventory, 100, self.max_price]),
            dtype=np.float32
        )

        # Price multipliers (elasticity simulation)
        # Lower price → higher demand
        self.price_to_multiplier = {
            self.min_price: 1.4,        # Low price → high demand
            self.base_price: 1.0,        # Medium price → base demand
            self.max_price: 0.6,         # High price → low demand
        }

        # State variables
        self.current_inventory = initial_inventory
        self.current_price = base_price
        self.last_demand = 0
        self.current_step = 0

        # Metrics tracking
        self.total_revenue = 0
        self.total_cost = 0
        self.stockouts = 0
        self.total_orders = 0

        # Random number generator
        self.np_random = None
        if seed is not None:
            self.seed(seed)

    def seed(self, seed: Optional[int] = None):
        """Set random seed."""
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def _get_price_multiplier(self, price: float) -> float:
        """
        Get demand multiplier based on price (simulates price elasticity).

        Args:
            price: Current price

        Returns:
            Demand multiplier
        """
        # Linear interpolation between price levels
        if price <= self.min_price:
            return self.price_to_multiplier[self.min_price]
        elif price >= self.max_price:
            return self.price_to_multiplier[self.max_price]
        elif price <= self.base_price:
            # Interpolate between min and base
            ratio = (price - self.min_price) / (self.base_price - self.min_price)
            return (
                self.price_to_multiplier[self.min_price] * (1 - ratio)
                + self.price_to_multiplier[self.base_price] * ratio
            )
        else:
            # Interpolate between base and max
            ratio = (price - self.base_price) / (self.max_price - self.base_price)
            return (
                self.price_to_multiplier[self.base_price] * (1 - ratio)
                + self.price_to_multiplier[self.max_price] * ratio
            )

    def _simulate_demand(self) -> int:
        """
        Simulate customer demand based on current price.

        Returns:
            Demand quantity
        """
        price_multiplier = self._get_price_multiplier(self.current_price)
        noise = self.np_random.normal(0, self.demand_noise_std)
        demand = max(0, (self.base_demand + noise) * price_multiplier)
        return int(np.round(demand))

    def _decode_action(self, action: int) -> Tuple[int, int]:
        """
        Decode combined action into price and reorder components.

        Args:
            action: Combined action index

        Returns:
            (price_action_idx, reorder_action_idx)
        """
        price_idx = action // self.n_reorder_actions
        reorder_idx = action % self.n_reorder_actions
        return price_idx, reorder_idx

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one time step.

        Args:
            action: Combined action (pricing + reordering)

        Returns:
            observation, reward, terminated, truncated, info
        """
        # Decode action
        price_idx, reorder_idx = self._decode_action(action)
        price_change = self.price_actions[price_idx]
        reorder_qty = self.reorder_actions[reorder_idx]

        # Update price
        new_price = self.current_price + price_change
        self.current_price = np.clip(new_price, self.min_price, self.max_price)

        # Process reorder
        order_cost = 0
        if reorder_qty > 0:
            order_cost = self.fixed_order_cost + self.variable_order_cost * reorder_qty
            self.current_inventory = min(
                self.current_inventory + reorder_qty,
                self.max_inventory
            )
            self.total_orders += 1

        # Simulate demand
        demand = self._simulate_demand()
        self.last_demand = demand

        # Process sales
        units_sold = min(demand, self.current_inventory)
        revenue = units_sold * self.current_price
        self.total_revenue += revenue

        # Update inventory
        self.current_inventory -= units_sold

        # Calculate costs
        holding_cost = self.current_inventory * self.holding_cost_per_unit
        stockout = max(0, demand - units_sold)
        stockout_penalty = stockout * self.stockout_penalty_per_unit

        if stockout > 0:
            self.stockouts += 1

        total_cost = holding_cost + order_cost + stockout_penalty
        self.total_cost += total_cost

        # Reward: profit for this period
        reward = revenue - total_cost

        # Update step counter
        self.current_step += 1
        terminated = self.current_step >= self.episode_length
        truncated = False

        # Get observation
        observation = self._get_observation()

        # Info dictionary
        info = {
            'inventory': self.current_inventory,
            'price': self.current_price,
            'demand': demand,
            'units_sold': units_sold,
            'revenue': revenue,
            'holding_cost': holding_cost,
            'order_cost': order_cost,
            'stockout': stockout,
            'stockout_penalty': stockout_penalty,
            'reward': reward,
            'step': self.current_step,
        }

        return observation, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation.

        Returns:
            State vector [inventory, last_demand, price]
        """
        return np.array(
            [self.current_inventory, self.last_demand, self.current_price],
            dtype=np.float32
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment.

        Args:
            seed: Random seed
            options: Additional options

        Returns:
            observation, info
        """
        if seed is not None:
            self.seed(seed)

        self.current_inventory = self.initial_inventory
        self.current_price = self.base_price
        self.last_demand = 0
        self.current_step = 0

        self.total_revenue = 0
        self.total_cost = 0
        self.stockouts = 0
        self.total_orders = 0

        observation = self._get_observation()
        info = {}

        return observation, info

    def render(self):
        """Render the environment state."""
        if self.current_step == 0:
            return

        print(f"Step: {self.current_step}/{self.episode_length}")
        print(f"Inventory: {self.current_inventory}")
        print(f"Price: ${self.current_price:.2f}")
        print(f"Last Demand: {self.last_demand}")
        print(f"Total Revenue: ${self.total_revenue:.2f}")
        print(f"Total Cost: ${self.total_cost:.2f}")
        print(f"Profit: ${self.total_revenue - self.total_cost:.2f}")
        print(f"Stockouts: {self.stockouts}")
        print("-" * 50)

    def close(self):
        """Clean up resources."""
        pass
