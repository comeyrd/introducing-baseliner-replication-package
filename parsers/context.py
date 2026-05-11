from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .schema import Execution, Host, Run, Sample, Scenario, Wraps
from tools.process_runner import ProcessReturn


@dataclass(frozen=True)
class ParseContext:
    """Everything a parser needs to turn a tool's output into normalized records.

    Built once per tool invocation by the orchestrator and passed to the parser.
    """
    result: ProcessReturn         # cmd, wall_time, stdout/stderr/output paths
    host: Host                    # collected once per experiment, reused across parsers
    scenario: Optional[Scenario]  # set by the experiment, not the parser
    repo_path: Optional[Path]     # for git_sha lookup
    wraps: Optional[Wraps] = None # set by orchestrator for nsys/rocprof


@dataclass
class ParsedExecution:
    """One execution and its children. The unit a parser emits per Execution."""
    execution: Execution
    runs: list[Run]
    samples: list[Sample]