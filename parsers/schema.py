from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Vendor = Literal["nvidia", "amd"]
Scenario = Literal["A1", "A2", "A3","B1","B2"]
Backend = Literal["cuda", "hip"]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Host(StrictModel):
    hostname: str
    os: str
    kernel: str
    cpu_model: str
    cpu_cores: int
    ram_bytes: int
    git_sha: Optional[str]


class Card(StrictModel):
    name: str
    vendor: Vendor
    short_id: str
    compute_capability: Optional[str] = None
    arch: Optional[str] = None
    sm_count: Optional[int] = None
    memory_bytes: Optional[int] = None
    driver_version: Optional[str] = None
    runtime_version: Optional[str] = None
    pci_bus_id: Optional[str] = None


class Wraps(StrictModel):
    tool: str
    tool_version: Optional[str] = None
    execution_id: Optional[str] = None

class Execution(StrictModel):
    execution_id: str=None
    tool: str=None
    tool_version: str=None
    cmd: str=None
    datetime: str=None
    backend:Backend=None
    scenario: Optional[Scenario] = None
    wall_time_s:float=None
    raw_config: dict[str, Any] = Field(default_factory=dict)
    host: Host=None
    card: Card=None
    wraps: Optional[Wraps] = None
    std_out:str=None
    std_err:str=None
    primary_file:str=None
    extra_file:str=None
class Run(StrictModel):
    run_id: str=None
    execution_id: str=None
    workload: str=None
    work_size: int=None
    notes: str = ""
    mean_ms:Optional[float]=None
    median_ms:Optional[float]=None
    noise_pct:Optional[float]=None
    nb_runs:int=None
    nb_subkernels: Optional[int] = 1
    gpu_time_s:Optional[float]=None
    cpu_time_s:Optional[float]=None
    memory_bandwidth_gbs:Optional[float]=None
    arithmetic_bandwidth_gflops:Optional[float]=None
    setup_host_ms:Optional[float] = None
    setup_device_ms:Optional[float] = None
    warmup_ms:Optional[float] = None
    fetch_result_ms:Optional[float] = None
    has_per_sample: bool=None
    wraps_run_id: Optional[str] = None

    raw_config: dict[str, Any] = Field(default_factory=dict)


# ---------- samples.jsonl ----------


class Sample(StrictModel):
    run_id: str
    sample_index: int
    batch_index: Optional[int] = None
    time_ms: float