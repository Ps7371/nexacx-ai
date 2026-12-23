"""Read-only access to the evaluation results that were already calculated and saved.

Nothing here computes a metric, calls a model or writes a file. Each result directory is opened
for reading, parsed, and handed to the page as it is. A missing or unreadable file is reported as
a problem (never raised), so the page can say so instead of failing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# frontend/support_ui/eval_data.py -> the repository root is three levels up.
RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "evaluation" / "results"

TRIAGE_RUN = "triage_baseline_20261222T133612Z-ebf846ea"
RETRIEVAL_RUN = "retrieval_eval_20261222T132849Z-fe67cb43"
AGENT_RUN = "retrieval_agent_eval_20261223T124249Z-c0c04418"

# directory -> (file name -> "json" | "jsonl"); the files each section reads, and nothing else.
TRIAGE_FILES = {"metrics_report.json": "json", "run_metadata.json": "json"}
RETRIEVAL_FILES = {"metrics.json": "json", "run_metadata.json": "json"}
AGENT_FILES = {
    "metrics.json": "json",
    "run_metadata.json": "json",
    "predictions.jsonl": "jsonl",
}


@dataclass(frozen=True)
class Artifacts:
    """The parsed files of one result directory, plus what could not be read."""

    directory: str
    path: Path
    files: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.problems


def _read(path: Path, kind: str) -> Any:
    text = path.read_text(encoding="utf-8")
    if kind == "jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def load(directory: str, files: dict[str, str], root: Path | None = None) -> Artifacts:
    """Read ``files`` from ``root / directory``. Never raises; problems are listed instead."""
    folder = (RESULTS_DIR if root is None else root) / directory
    parsed: dict[str, Any] = {}
    problems: list[str] = []
    if not folder.is_dir():
        return Artifacts(directory, folder, {}, [f"The result folder {directory} was not found."])
    for name, kind in files.items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{name} is missing.")
            continue
        try:
            parsed[name] = _read(path, kind)
        except (OSError, ValueError) as error:  # ValueError covers JSONDecodeError
            problems.append(f"{name} could not be read ({type(error).__name__}).")
    return Artifacts(directory, folder, parsed, problems)


def load_triage(root: Path | None = None) -> Artifacts:
    return load(TRIAGE_RUN, TRIAGE_FILES, root)


def load_retrieval(root: Path | None = None) -> Artifacts:
    return load(RETRIEVAL_RUN, RETRIEVAL_FILES, root)


def load_agent(root: Path | None = None) -> Artifacts:
    return load(AGENT_RUN, AGENT_FILES, root)
