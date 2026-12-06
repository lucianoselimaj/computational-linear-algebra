"""Run from the repository root: python pageRank/experiments/run_pagerank.py --config ..."""
import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pageRank" / "src"))

from common.config import Config  # noqa: E402
from prcert.runner import ExperimentRunner  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="PageRank certified rankings experiment")
    parser.add_argument("--config", required=True, help="Path to YAML configuration")
    args = parser.parse_args()
    config = Config.from_yaml(args.config)
    summary = ExperimentRunner(config, REPO_ROOT).run()
    columns = ["graph", "alpha", "iterations", "certified_iteration",
               "stably_correct_iteration", "truth_type", "certificate_sound", "bound_valid"]
    print(summary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
