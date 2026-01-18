"""Configuration management for the people counter application."""

import yaml
import os
from typing import Dict, Any, Optional
from pathlib import Path


class ConfigManager:
    """Manages configuration loading, validation, and access."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.

        Args:
            config_path: Path to configuration file. If None, uses default config.
        """
        if config_path is None:
            # Use default config in configs directory
            base_dir = Path(__file__).parent.parent.parent
            config_path = base_dir / "configs" / "default_config.yaml"

        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._validate_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)

        return config

    def _validate_config(self):
        """Validate configuration values."""
        # Validate required sections
        required_sections = ['video', 'detection', 'tracking', 'counting_line',
                           'visualization', 'logging', 'performance']

        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required configuration section: {section}")

        # Validate detection settings
        valid_models = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x']
        if self.config['detection']['model'] not in valid_models:
            raise ValueError(f"Invalid model. Must be one of: {valid_models}")

        if not 0 <= self.config['detection']['confidence_threshold'] <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")

        # Validate counting line
        start = self.config['counting_line']['start_point']
        end = self.config['counting_line']['end_point']

        if not (isinstance(start, list) and len(start) == 2):
            raise ValueError("start_point must be a list of two values [x, y]")

        if not (isinstance(end, list) and len(end) == 2):
            raise ValueError("end_point must be a list of two values [x, y]")

        # Validate logging formats
        valid_formats = ['csv', 'json']
        for fmt in self.config['logging']['formats']:
            if fmt not in valid_formats:
                raise ValueError(f"Invalid logging format: {fmt}. Must be one of: {valid_formats}")

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.

        Args:
            key_path: Configuration key path (e.g., 'detection.model')
            default: Default value if key not found

        Returns:
            Configuration value

        Example:
            >>> config.get('detection.model')
            'yolov8s'
        """
        keys = key_path.split('.')
        value = self.config

        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key_path: str, value: Any):
        """
        Set configuration value using dot notation.

        Args:
            key_path: Configuration key path (e.g., 'detection.model')
            value: New value to set
        """
        keys = key_path.split('.')
        config = self.config

        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]

        config[keys[-1]] = value

    def save(self, output_path: Optional[str] = None):
        """
        Save current configuration to YAML file.

        Args:
            output_path: Path to save configuration. If None, overwrites current file.
        """
        if output_path is None:
            output_path = self.config_path
        else:
            output_path = Path(output_path)

        with open(output_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self.config.copy()

    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access to top-level config sections."""
        return self.config[key]

    def __repr__(self) -> str:
        """String representation of configuration."""
        return f"ConfigManager(config_path='{self.config_path}')"


def create_config_from_dict(config_dict: Dict[str, Any]) -> ConfigManager:
    """
    Create a ConfigManager instance from a dictionary.

    Args:
        config_dict: Configuration dictionary

    Returns:
        ConfigManager instance
    """
    # Create a temporary ConfigManager with default config
    config_manager = ConfigManager()
    config_manager.config = config_dict
    config_manager._validate_config()
    return config_manager
