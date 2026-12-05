"""Write reproducible experiment tables, figures, histories and metadata."""
import json
import os
import platform
import re
import sys
from pathlib import Path

import matplotlib
import numpy
import pandas
import scipy
import yaml


class ResultsWriter:
    def __init__(self, root, output_dir, prefix):
        self.root = Path(root).resolve()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", prefix):
            raise ValueError("Experiment prefix must use letters, numbers, '_' or '-'")
        self.prefix = prefix
        self.output = self.root / output_dir
        self.tables = self.output / "tables"
        self.figures = self.output / "figures"
        self.histories = self.tables / "histories"
        for directory in (self.tables, self.figures, self.histories):
            directory.mkdir(parents=True, exist_ok=True)

    def _filename(self, directory, name, extension):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Output name must contain only letters, numbers, '_' or '-'")
        return directory / f"{self.prefix}_{name}.{extension}"

    def save_table(self, name, table):
        path = self._filename(self.tables, name, "csv")
        table.to_csv(path, index=False)
        return path

    def save_history(self, name, table):
        path = self._filename(self.histories, name, "csv")
        table.to_csv(path, index=False)
        return path

    def save_figure(self, name, figure, dpi):
        path = self._filename(self.figures, name, "png")
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return path

    def write_metadata(self, config):
        cfg_path = self._filename(self.tables, "config_resolved", "yaml")
        with cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
        environment = {
            "python": sys.version.split()[0], "numpy": numpy.__version__,
            "scipy": scipy.__version__, "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__, "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        }
        env_path = self._filename(self.tables, "environment", "json")
        env_path.write_text(json.dumps(environment, indent=2), encoding="utf-8")
        return cfg_path, env_path
