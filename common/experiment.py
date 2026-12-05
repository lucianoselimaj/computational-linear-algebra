"""Shared base class, without algorithm-specific assumptions."""
from abc import ABC, abstractmethod
from pathlib import Path

from common.logging_utils import get_logger, setup_logging
from common.results_io import ResultsWriter
from common.seeds import SeedManager


class BaseExperiment(ABC):
    def __init__(self, config, root):
        self.config = config
        self.root = Path(root).resolve()
        setup_logging(config.get("experiment.log_level"))
        self.logger = get_logger(type(self).__name__)
        self.seeds = SeedManager(config.get("experiment.master_seed"))
        self.writer = ResultsWriter(self.root, config.get("experiment.output_dir"),
                                    config.get("experiment.name"))

    @abstractmethod
    def run(self):
        """Execute a fully configured experiment."""
