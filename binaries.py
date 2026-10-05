# tools/binaries.py
from dataclasses import dataclass
from pathlib import Path
import json

@dataclass(frozen=True)
class Binaries:
    baseliner: str = "./build/baseliner-blas"
    minimal:   str = "./build/minimal-blas"
    nvbench:   str = "./build/nvbench-blas"
    primbench: str = "./build/primbench-blas"

def load_binaries(path="binaries.json") -> Binaries:
    p = Path(path)
    if not p.exists():
        return Binaries()          # no file -> defaults
    return Binaries(**json.loads(p.read_text()))