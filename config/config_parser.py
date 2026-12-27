"""Config parser module."""

import os
import yaml
from pydantic import BaseModel


# TODO: Add configuration validation and error handling
class AppConfig(BaseModel):
    """Top-level application configuration object."""

    pass


def load_from_config(path: str) -> AppConfig:
    """Load application configuration from a YAML file.

    Parses the specified YAML file and returns an AppConfig object
    composed of validated sub-configs.

    Args:
        path (str): Path to the configuration YAML file.

    Returns:
        AppConfig: A fully populated configuration object.
    """
    with open(path, "r") as f:
        data = yaml.safe_load(f)

    return AppConfig(**data)


def save_to_config(
    path: str, config: AppConfig, name: str = "config", str_format: str = "yaml"
) -> None:
    """Save an AppConfig object to disk in YAML or JSON format.

    Args:
        path (str): Destination directory to save the file.
        config (AppConfig): The configuration object to serialize.
        name (str, optional): Filename prefix (without extension). Defaults to "config".
        str_format (str, optional): Output format, either "yaml" or "json". Defaults to "yaml".

    Raises:
        Exception: If an unsupported format is specified.
    """
    dst = os.path.join(path, f"{name}.{str_format}")

    with open(dst, "w") as f:
        if str_format == "yaml":
            yaml.safe_dump(config.model_dump(), f, indent=2, sort_keys=False)
        elif str_format == "json":
            f.write(config.model_dump_json(indent=2))
        else:
            raise Exception("Accepted formats are yaml or json")

    pass