"""Shared functions for reproducible experiment outputs."""
import json
import platform
import os
from importlib.metadata import version
from pathlib import Path
import yaml


def prepare_results(root, settings):
    exp = settings["experiment"]
    output = Path(root) / exp["output_dir"]
    tables, figures = output / "tables", output / "figures"
    for directory in (tables, figures, tables / "histories"):
        directory.mkdir(parents=True, exist_ok=True)
    prefix = exp["name"]
    (tables / f"{prefix}_config_resolved.yaml").write_text(
        yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    environment = {name: version(name) for name in
                   ("numpy", "scipy", "pandas", "matplotlib", "pyyaml")}
    environment.update(python=platform.python_version(), platform=platform.platform(),
                       processor=platform.processor(), logical_cpus=os.cpu_count())
    (tables / f"{prefix}_environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8")
    return output, tables, figures, prefix


def save_table(directory, prefix, name, table):
    path = directory / f"{prefix}_{name}.csv"
    table.to_csv(path, index=False)
    return path


def save_figure(directory, prefix, name, figure, dpi):
    path = directory / f"{prefix}_{name}.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
