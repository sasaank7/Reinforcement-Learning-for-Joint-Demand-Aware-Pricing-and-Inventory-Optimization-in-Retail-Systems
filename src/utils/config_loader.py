"""Configuration loader utility."""

import yaml
from pathlib import Path
from typing import Any, Dict


class Config:
    """Configuration management class."""

    def __init__(self, config_path: str = None):
        """
        Initialize configuration.

        Args:
            config_path: Path to config YAML file. If None, uses default.
        """
        if config_path is None:
            # Default path
            base_dir = Path(__file__).parent.parent.parent
            config_path = base_dir / "config" / "config.yaml"

        self.config_path = Path(config_path)
        self._config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.

        Args:
            key: Configuration key (e.g., 'environment.max_inventory')
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value

    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section.

        Args:
            section: Section name (e.g., 'environment', 'qlearning')

        Returns:
            Configuration dictionary for the section
        """
        return self._config.get(section, {})

    @property
    def env_config(self) -> Dict[str, Any]:
        """Get environment configuration."""
        return self.get_section('environment')

    @property
    def qlearning_config(self) -> Dict[str, Any]:
        """Get Q-Learning configuration."""
        return self.get_section('qlearning')

    @property
    def dqn_config(self) -> Dict[str, Any]:
        """Get DQN configuration."""
        return self.get_section('dqn')

    @property
    def training_config(self) -> Dict[str, Any]:
        """Get training configuration."""
        return self.get_section('training')

    @property
    def viz_config(self) -> Dict[str, Any]:
        """Get visualization configuration."""
        return self.get_section('visualization')


# Global config instance
_global_config = None


def get_config(config_path: str = None) -> Config:
    """
    Get global configuration instance.

    Args:
        config_path: Path to config file (only used on first call)

    Returns:
        Config instance
    """
    global _global_config
    if _global_config is None:
        _global_config = Config(config_path)
    return _global_config
