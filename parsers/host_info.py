# host_info.py
from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .schema import Card, Host, Vendor


def _read_os_release() -> tuple[str, str]:
    """Return (pretty_name, kernel)."""
    pretty = platform.system()
    try:
        with open("/etc/os-release") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    pretty = line.split("=", 1)[1].strip().strip('"')
                    break
    except OSError:
        pass
    return pretty, platform.release()


def _read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _read_ram_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb * 1024
    except OSError:
        pass
    return 0


def _git_sha(repo_path: Path) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def collect_host(repo_path: Optional[Path] = None) -> Host:
    pretty, kernel = _read_os_release()
    return Host(
        hostname=socket.gethostname(),
        os=pretty,
        kernel=kernel,
        cpu_model=_read_cpu_model(),
        cpu_cores=os.cpu_count() or 0,
        ram_bytes=_read_ram_bytes(),
        git_sha=_git_sha(repo_path) if repo_path else None,
    )


def collect_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _nvidia_driver() -> Optional[str]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            first = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
            return first or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _amd_driver() -> Optional[str]:
    if not shutil.which("rocm-smi"):
        return None
    try:
        result = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "Driver version" in line:
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def autofill_card(card: Card) -> Card:
    """Fill driver_version on the card if missing, based on vendor."""
    if card.driver_version is not None:
        return card
    update = card.model_dump()
    if card.vendor == "nvidia":
        update["driver_version"] = _nvidia_driver()
    elif card.vendor == "amd":
        update["driver_version"] = _amd_driver()
    return Card(**update)

_ACTIVE_CARD: Optional[Card] = None

def set_active_card(card: Card) -> None:
    """Saves the card as the currently active one globally."""
    global _ACTIVE_CARD
    # We can automatically fill the driver version when saving it
    _ACTIVE_CARD = card

def get_active_card() -> Optional[Card]:
    """Allows other modules to retrieve the currently active card."""
    if _ACTIVE_CARD is None:
        # Optional: Raise an error or handle discovery if it wasn't set
        raise RuntimeError("No active card has been set yet.")
    return _ACTIVE_CARD