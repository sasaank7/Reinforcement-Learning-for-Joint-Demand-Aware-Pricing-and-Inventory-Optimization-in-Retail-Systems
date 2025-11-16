"""
Streamlit Application for RL Inventory & Pricing System.

This app provides an interactive interface for:
- Training RL agents (Q-Learning and DQN)
- Visualizing agent performance
- Comparing different strategies
- Running simulations with custom parameters
"""

import streamlit as st
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Optional
import time

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from environments.retail_environment import RetailEnvironment
from agents.qlearning_agent import QLearningAgent
from utils.config_loader import get_config
from utils.evaluation import Evaluator, BaselinePolicy
from visualization.plots import Visualizer

# Page configuration
st.set_page_config(
    page_title="RL Inventory & Pricing System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #A23B72;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'trained_agent' not in st.session_state:
    st.session_state.trained_agent = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'env' not in st.session_state:
    st.session_state.env = None


def create_environment(params: Dict) -> RetailEnvironment:
    """Create environment from parameters."""
    env = RetailEnvironment(
        max_inventory=params['max_inventory'],
        initial_inventory=params['initial_inventory'],
        max_price=params['max_price'],
        min_price=params['min_price'],
        base_price=params['base_price'],
        base_demand=params['base_demand'],
        demand_noise_std=params['demand_noise_std'],
        holding_cost_per_unit=params['holding_cost_per_unit'],
        stockout_penalty_per_unit=params['stockout_penalty_per_unit'],
        fixed_order_cost=params['fixed_order_cost'],
        variable_order_cost=params['variable_order_cost'],
        episode_length=params['episode_length'],
        seed=42,
    )
    return env


def run_simulation(env, agent, deterministic: bool = True):
    """Run single episode simulation."""
    observation, _ = env.reset()
    done = False

    trajectory = {
        'inventory': [],
        'price': [],
        'demand': [],
        'reward': [],
        'revenue': [],
        'cost': [],
        'units_sold': []
    }

    while not done:
        if hasattr(agent, 'select_action'):
            action = agent.select_action(observation, training=False)
        else:
            action, _ = agent.predict(observation, deterministic=deterministic)

        observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        trajectory['inventory'].append(info['inventory'])
        trajectory['price'].append(info['price'])
        trajectory['demand'].append(info['demand'])
        trajectory['reward'].append(reward)
        trajectory['revenue'].append(info['revenue'])
        trajectory['cost'].append(info['holding_cost'] + info['order_cost'] + info['stockout_penalty'])
        trajectory['units_sold'].append(info['units_sold'])

    return trajectory


def main():
    # Title
    st.markdown('<h1 class="main-header">🎯 RL Inventory & Dynamic Pricing System</h1>', unsafe_allow_html=True)
    st.markdown("### Joint Optimization using Reinforcement Learning")

    # Sidebar
    st.sidebar.title("⚙️ Configuration")

    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Home", "🎓 Train Agent", "📊 Evaluate & Compare", "🎮 Interactive Simulation", "📈 Analytics"]
    )

    # Environment parameters
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Environment Parameters")

    with st.sidebar.expander("📦 Inventory Settings"):
        max_inventory = st.number_input("Max Inventory", value=100, min_value=50, max_value=500)
        initial_inventory = st.number_input("Initial Inventory", value=50, min_value=0, max_value=max_inventory)
        holding_cost = st.number_input("Holding Cost (per unit)", value=0.5, min_value=0.0, max_value=5.0, step=0.1)
        stockout_penalty = st.number_input("Stockout Penalty", value=5.0, min_value=0.0, max_value=20.0, step=0.5)

    with st.sidebar.expander("💰 Pricing Settings"):
        min_price = st.number_input("Min Price", value=5.0, min_value=1.0, max_value=10.0, step=0.5)
        max_price = st.number_input("Max Price", value=15.0, min_value=10.0, max_value=30.0, step=0.5)
        base_price = st.number_input("Base Price", value=10.0, min_value=min_price, max_value=max_price, step=0.5)

    with st.sidebar.expander("📈 Demand Settings"):
        base_demand = st.number_input("Base Demand", value=20, min_value=5, max_value=100)
        demand_noise = st.number_input("Demand Noise (σ)", value=3.0, min_value=0.0, max_value=10.0, step=0.5)

    with st.sidebar.expander("🚚 Ordering Costs"):
        fixed_order_cost = st.number_input("Fixed Order Cost", value=10.0, min_value=0.0, max_value=50.0, step=1.0)
        variable_order_cost = st.number_input("Variable Cost (per unit)", value=2.0, min_value=0.0, max_value=10.0, step=0.5)

    episode_length = st.sidebar.number_input("Episode Length (days)", value=90, min_value=30, max_value=365)

    # Create environment parameters
    env_params = {
        'max_inventory': max_inventory,
        'initial_inventory': initial_inventory,
        'max_price': max_price,
        'min_price': min_price,
        'base_price': base_price,
        'base_demand': base_demand,
        'demand_noise_std': demand_noise,
        'holding_cost_per_unit': holding_cost,
        'stockout_penalty_per_unit': stockout_penalty,
        'fixed_order_cost': fixed_order_cost,
        'variable_order_cost': variable_order_cost,
        'episode_length': episode_length,
    }

    # Page routing
    if page == "🏠 Home":
        show_home_page()
    elif page == "🎓 Train Agent":
        show_training_page(env_params)
    elif page == "📊 Evaluate & Compare":
        show_evaluation_page(env_params)
    elif page == "🎮 Interactive Simulation":
        show_simulation_page(env_params)
    elif page == "📈 Analytics":
        show_analytics_page(env_params)


def show_home_page():
    """Display home page with project overview."""
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🎯 Project Overview")
        st.markdown("""
        This system uses **Reinforcement Learning** to optimize two critical retail decisions:

        1. **Dynamic Pricing**: Automatically adjust product prices based on demand and inventory
        2. **Inventory Management**: Determine optimal reorder quantities and timing

        The system learns from experience to maximize long-term profit while:
        - Minimizing stockouts
        - Reducing holding costs
        - Responding to demand fluctuations
        """)

    with col2:
        st.markdown("### 🤖 Available Algorithms")
        st.markdown("""
        **Q-Learning (Tabular RL)**
        - Fast training
        - Discrete state space
        - Good for simple problems
        - Interpretable Q-table

        **DQN (Deep RL)**
        - Handles complex states
        - Neural network approximation
        - Better generalization
        - Smoother policies
        """)

    st.markdown("---")

    # Key Features
    st.markdown("### ✨ Key Features")

    feat_col1, feat_col2, feat_col3 = st.columns(3)

    with feat_col1:
        st.markdown("""
        **🎓 Training**
        - Multiple RL algorithms
        - Customizable hyperparameters
        - Real-time monitoring
        - Model checkpointing
        """)

    with feat_col2:
        st.markdown("""
        **📊 Evaluation**
        - Compare multiple agents
        - Baseline policies
        - Performance metrics
        - Statistical analysis
        """)

    with feat_col3:
        st.markdown("""
        **🎮 Simulation**
        - Interactive testing
        - Custom scenarios
        - Visual feedback
        - Policy inspection
        """)

    st.markdown("---")

    # Quick Start
    st.markdown("### 🚀 Quick Start")
    st.markdown("""
    1. **Configure** environment parameters in the sidebar
    2. **Train** an agent using Q-Learning or DQN
    3. **Evaluate** performance against baselines
    4. **Simulate** with your trained agent
    5. **Analyze** results and insights
    """)


def show_training_page(env_params: Dict):
    """Display training page."""
    st.markdown("---")
    st.markdown('<h2 class="sub-header">🎓 Train RL Agent</h2>', unsafe_allow_html=True)

    # Algorithm selection
    col1, col2 = st.columns([1, 2])

    with col1:
        algorithm = st.selectbox("Select Algorithm", ["Q-Learning", "DQN"])

    with col2:
        st.info(f"Selected: **{algorithm}** - {'Tabular RL' if algorithm == 'Q-Learning' else 'Deep RL'}")

    st.markdown("---")

    # Training parameters
    if algorithm == "Q-Learning":
        col1, col2, col3 = st.columns(3)

        with col1:
            num_episodes = st.number_input("Number of Episodes", value=10000, min_value=1000, max_value=100000, step=1000)
            learning_rate = st.number_input("Learning Rate (α)", value=0.1, min_value=0.001, max_value=1.0, step=0.01)

        with col2:
            discount_factor = st.number_input("Discount Factor (γ)", value=0.95, min_value=0.0, max_value=1.0, step=0.05)
            epsilon_start = st.number_input("Initial Epsilon", value=1.0, min_value=0.0, max_value=1.0, step=0.1)

        with col3:
            epsilon_end = st.number_input("Final Epsilon", value=0.05, min_value=0.0, max_value=1.0, step=0.01)
            epsilon_decay = st.number_input("Epsilon Decay", value=0.9995, min_value=0.9, max_value=1.0, step=0.0001, format="%.4f")

        # Train button
        if st.button("🚀 Start Training", type="primary"):
            train_qlearning_agent(env_params, num_episodes, learning_rate, discount_factor,
                                 epsilon_start, epsilon_end, epsilon_decay)

    else:  # DQN
        st.info("DQN training is compute-intensive. For demonstration, use pre-configured settings or train Q-Learning first.")
        st.markdown("DQN training is best done via command line. See documentation for details.")

    # Display trained agent info
    if st.session_state.trained_agent is not None:
        st.markdown("---")
        st.success("✅ Agent trained successfully!")

        if st.session_state.training_history is not None:
            st.markdown("### Training Progress")

            # Plot training curve
            fig, ax = plt.subplots(figsize=(12, 5))
            rewards = st.session_state.training_history

            # Moving average
            window = min(100, len(rewards) // 10)
            if len(rewards) >= window:
                moving_avg = pd.Series(rewards).rolling(window=window).mean()
                ax.plot(moving_avg, linewidth=2, color='#2E86AB', label=f'{window}-Episode Average')

            ax.set_xlabel('Episode')
            ax.set_ylabel('Total Reward')
            ax.set_title('Training Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)

            st.pyplot(fig)


def train_qlearning_agent(env_params, num_episodes, lr, gamma, eps_start, eps_end, eps_decay):
    """Train Q-Learning agent."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    metric_cols = st.columns(4)

    # Create environment
    env = create_environment(env_params)

    # Create agent
    agent = QLearningAgent(
        n_actions=env.action_space.n,
        inventory_buckets=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        price_levels=3,
        demand_buckets=[0, 10, 20, 30, 40],
        learning_rate=lr,
        discount_factor=gamma,
        epsilon_start=eps_start,
        epsilon_end=eps_end,
        epsilon_decay=eps_decay,
        min_price=env_params['min_price'],
        max_price=env_params['max_price'],
        base_price=env_params['base_price'],
    )

    # Training loop
    log_interval = max(num_episodes // 100, 1)

    for episode in range(num_episodes):
        metrics = agent.train_episode(env)

        if (episode + 1) % log_interval == 0:
            progress = (episode + 1) / num_episodes
            progress_bar.progress(progress)
            status_text.text(f"Episode {episode + 1}/{num_episodes} - Epsilon: {agent.epsilon:.4f}")

            # Update metrics
            recent_rewards = agent.episode_rewards[-100:]
            with metric_cols[0]:
                st.metric("Episodes", f"{episode + 1}")
            with metric_cols[1]:
                st.metric("Avg Reward (100)", f"{np.mean(recent_rewards):.2f}")
            with metric_cols[2]:
                st.metric("Epsilon", f"{agent.epsilon:.4f}")
            with metric_cols[3]:
                st.metric("Progress", f"{progress*100:.1f}%")

    # Save trained agent
    st.session_state.trained_agent = agent
    st.session_state.training_history = agent.episode_rewards
    st.session_state.env = env

    progress_bar.progress(1.0)
    status_text.text("Training complete! ✅")


def show_evaluation_page(env_params: Dict):
    """Display evaluation and comparison page."""
    st.markdown("---")
    st.markdown('<h2 class="sub-header">📊 Evaluate & Compare Agents</h2>', unsafe_allow_html=True)

    if st.session_state.trained_agent is None:
        st.warning("⚠️ No trained agent found. Please train an agent first in the 'Train Agent' page.")
        return

    env = create_environment(env_params)
    evaluator = Evaluator(env, n_episodes=100)

    st.markdown("### Evaluation Settings")
    n_eval_episodes = st.slider("Number of Evaluation Episodes", 10, 200, 100)

    if st.button("🔍 Run Evaluation", type="primary"):
        with st.spinner("Evaluating agents and baselines..."):
            # Evaluate trained agent
            agent_results = evaluator.evaluate_agent(st.session_state.trained_agent)

            # Evaluate baselines
            baseline_results = {
                'Fixed Policy': evaluator.evaluate_baseline(BaselinePolicy.fixed_policy, "Fixed Policy"),
                'Inventory-Based': evaluator.evaluate_baseline(BaselinePolicy.inventory_based_policy, "Inventory-Based"),
                'Demand-Based': evaluator.evaluate_baseline(BaselinePolicy.demand_based_policy, "Demand-Based"),
            }

            # Display results
            st.markdown("---")
            st.markdown("### 📈 Performance Comparison")

            # Metrics table
            comparison_data = {
                'Agent': ['Trained Agent'] + list(baseline_results.keys()),
                'Mean Reward': [agent_results['mean_reward']] + [r['mean_reward'] for r in baseline_results.values()],
                'Mean Profit': [agent_results['mean_profit']] + [r['mean_profit'] for r in baseline_results.values()],
                'Mean Revenue': [agent_results['mean_revenue']] + [r['mean_revenue'] for r in baseline_results.values()],
                'Stockouts': [agent_results['mean_stockouts']] + [r['mean_stockouts'] for r in baseline_results.values()],
            }

            df = pd.DataFrame(comparison_data)
            st.dataframe(df.style.highlight_max(axis=0, subset=['Mean Reward', 'Mean Profit', 'Mean Revenue'])
                                  .highlight_min(axis=0, subset=['Stockouts']),
                        use_container_width=True)

            # Visualizations
            st.markdown("### 📊 Visual Comparison")

            col1, col2 = st.columns(2)

            with col1:
                # Profit comparison
                fig, ax = plt.subplots(figsize=(8, 6))
                agents = df['Agent']
                profits = df['Mean Profit']
                colors = ['#2E86AB'] + ['#A23B72', '#F18F01', '#C73E1D'][:len(baseline_results)]

                bars = ax.bar(agents, profits, color=colors, alpha=0.7)
                ax.set_ylabel('Mean Profit ($)')
                ax.set_title('Profit Comparison')
                ax.tick_params(axis='x', rotation=45)
                plt.tight_layout()
                st.pyplot(fig)

            with col2:
                # Stockouts comparison
                fig, ax = plt.subplots(figsize=(8, 6))
                stockouts = df['Stockouts']

                bars = ax.bar(agents, stockouts, color=colors, alpha=0.7)
                ax.set_ylabel('Mean Stockouts')
                ax.set_title('Stockout Comparison (Lower is Better)')
                ax.tick_params(axis='x', rotation=45)
                plt.tight_layout()
                st.pyplot(fig)


def show_simulation_page(env_params: Dict):
    """Display interactive simulation page."""
    st.markdown("---")
    st.markdown('<h2 class="sub-header">🎮 Interactive Simulation</h2>', unsafe_allow_html=True)

    if st.session_state.trained_agent is None:
        st.warning("⚠️ No trained agent found. Please train an agent first or select a baseline policy.")

        # Allow baseline simulation
        st.markdown("### Run Baseline Policy Simulation")
        policy_choice = st.selectbox("Select Baseline Policy",
                                     ["Fixed Policy", "Inventory-Based", "Demand-Based"])

        if st.button("🎮 Run Simulation"):
            env = create_environment(env_params)
            policy_map = {
                "Fixed Policy": BaselinePolicy.fixed_policy,
                "Inventory-Based": BaselinePolicy.inventory_based_policy,
                "Demand-Based": BaselinePolicy.demand_based_policy,
            }

            trajectory = run_baseline_simulation(env, policy_map[policy_choice])
            display_trajectory(trajectory, policy_choice)

    else:
        st.markdown("### Simulate Trained Agent")

        if st.button("🎮 Run Simulation", type="primary"):
            env = create_environment(env_params)
            trajectory = run_simulation(env, st.session_state.trained_agent)
            display_trajectory(trajectory, "Trained Agent")


def run_baseline_simulation(env, policy_fn):
    """Run baseline policy simulation."""
    observation, _ = env.reset()
    done = False

    trajectory = {
        'inventory': [],
        'price': [],
        'demand': [],
        'reward': [],
        'revenue': [],
        'cost': [],
        'units_sold': []
    }

    while not done:
        action = policy_fn(observation, env)
        observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        trajectory['inventory'].append(info['inventory'])
        trajectory['price'].append(info['price'])
        trajectory['demand'].append(info['demand'])
        trajectory['reward'].append(reward)
        trajectory['revenue'].append(info['revenue'])
        trajectory['cost'].append(info['holding_cost'] + info['order_cost'] + info['stockout_penalty'])
        trajectory['units_sold'].append(info['units_sold'])

    return trajectory


def display_trajectory(trajectory: Dict, agent_name: str):
    """Display simulation trajectory."""
    st.markdown("---")
    st.markdown(f"### 📈 Simulation Results: {agent_name}")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    total_revenue = sum(trajectory['revenue'])
    total_cost = sum(trajectory['cost'])
    total_profit = total_revenue - total_cost
    stockouts = sum([1 for i, d in enumerate(trajectory['demand']) if d > trajectory['units_sold'][i]])

    with col1:
        st.metric("Total Profit", f"${total_profit:.2f}")
    with col2:
        st.metric("Total Revenue", f"${total_revenue:.2f}")
    with col3:
        st.metric("Total Cost", f"${total_cost:.2f}")
    with col4:
        st.metric("Stockouts", stockouts)

    # Trajectory plots
    st.markdown("### Time Series")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(trajectory['inventory'], linewidth=2, color='#2E86AB')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Inventory')
        ax.set_title('Inventory Over Time')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(trajectory['demand'], linewidth=2, color='#F18F01', label='Demand')
        ax.plot(trajectory['units_sold'], linewidth=2, color='#2E86AB', label='Units Sold', linestyle='--')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Units')
        ax.set_title('Demand vs Sales')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(trajectory['price'], linewidth=2, color='#A23B72')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Price ($)')
        ax.set_title('Price Over Time')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(trajectory['reward'], linewidth=2, color='#C73E1D')
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Reward')
        ax.set_title('Reward Over Time')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)


def show_analytics_page(env_params: Dict):
    """Display analytics and insights page."""
    st.markdown("---")
    st.markdown('<h2 class="sub-header">📈 Analytics & Insights</h2>', unsafe_allow_html=True)

    if st.session_state.trained_agent is None:
        st.warning("⚠️ No trained agent found. Please train an agent first.")
        return

    st.markdown("### Agent Performance Analysis")

    # Run multiple simulations for statistics
    if st.button("🔍 Generate Analytics", type="primary"):
        env = create_environment(env_params)

        with st.spinner("Running simulations and generating analytics..."):
            # Run 50 episodes
            all_trajectories = []
            for _ in range(50):
                trajectory = run_simulation(env, st.session_state.trained_agent)
                all_trajectories.append(trajectory)

            # Aggregate statistics
            avg_inventory = np.mean([np.mean(t['inventory']) for t in all_trajectories])
            avg_price = np.mean([np.mean(t['price']) for t in all_trajectories])
            avg_profit = np.mean([sum(t['revenue']) - sum(t['cost']) for t in all_trajectories])

            st.markdown("### 📊 Key Statistics (50 Episodes)")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Average Inventory", f"{avg_inventory:.1f} units")
                st.metric("Inventory Utilization", f"{(avg_inventory / env_params['max_inventory'] * 100):.1f}%")

            with col2:
                st.metric("Average Price", f"${avg_price:.2f}")
                price_range = f"${env_params['min_price']:.2f} - ${env_params['max_price']:.2f}"
                st.metric("Price Range", price_range)

            with col3:
                st.metric("Average Profit", f"${avg_profit:.2f}")
                avg_revenue = np.mean([sum(t['revenue']) for t in all_trajectories])
                st.metric("Average Revenue", f"${avg_revenue:.2f}")

            # Price-Demand scatter
            st.markdown("### Price-Demand Relationship")

            all_prices = []
            all_demands = []
            for t in all_trajectories:
                all_prices.extend(t['price'])
                all_demands.extend(t['demand'])

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(all_prices, all_demands, alpha=0.3, s=20, color='#2E86AB')

            # Trend line
            z = np.polyfit(all_prices, all_demands, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(all_prices), max(all_prices), 100)
            ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f'Trend: y = {z[0]:.2f}x + {z[1]:.2f}')

            ax.set_xlabel('Price ($)')
            ax.set_ylabel('Demand')
            ax.set_title('Price Elasticity of Demand')
            ax.legend()
            ax.grid(True, alpha=0.3)

            st.pyplot(fig)


if __name__ == "__main__":
    main()
