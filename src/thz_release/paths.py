"""Resolve repository data for an editable install or a source checkout."""

from pathlib import Path


def find_root():
    for path in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (path / "configs" / "paper" / "cases.json").is_file():
            return path
    raise FileNotFoundError("Install in editable mode or run from the repository root.")


ROOT = find_root()
CONFIG = ROOT / "configs" / "paper"
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"
