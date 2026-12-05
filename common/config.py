"""Generic YAML configuration and dotted-key validation."""
from copy import deepcopy
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """An invalid or incomplete experiment configuration."""


_MISSING = object()


class Config:
    def __init__(self, data):
        if not isinstance(data, dict):
            raise ConfigError("Configuration root must be a mapping")
        self._data = deepcopy(data)

    @classmethod
    def from_yaml(cls, path):
        path = Path(path)
        try:
            with path.open(encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"Cannot load YAML from {path}: {exc}") from exc
        return cls(data)

    def get(self, dotted_key, default=_MISSING):
        current = self._data
        for key in dotted_key.split("."):
            if not isinstance(current, dict) or key not in current:
                if default is not _MISSING:
                    return default
                raise ConfigError(f"Missing required config key: '{dotted_key}'")
            current = current[key]
        return deepcopy(current)

    def validate(self, rules):
        """Rules map dotted keys to callables returning True for valid values."""
        for key, rule in rules.items():
            value = self.get(key)
            try:
                valid = rule(value)
            except (TypeError, ValueError, KeyError) as exc:
                raise ConfigError(f"Invalid '{key}': {value!r} ({exc})") from exc
            if not valid:
                raise ConfigError(f"Invalid '{key}': {value!r}")
        return self

    def to_dict(self):
        return deepcopy(self._data)
