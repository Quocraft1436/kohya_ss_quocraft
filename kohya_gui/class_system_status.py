"""CPU, RAM, and per-GPU status for the page header.

GPU state is TRAINING when a kohya training process is on that GPU, or when
the running queue job names that GPU index. Otherwise the state is IDLE.
"""

import csv
import io
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set

import psutil

from .class_training_queue import training_queue
from .custom_logging import setup_logging

log = setup_logging()

_CACHE_SECONDS = 1.0
_cache_lock = threading.Lock()
_cache: Dict[str, Any] = {"at": 0.0, "data": None}
_gpu_warned = False


def _warn_gpu_once(message: str) -> None:
    global _gpu_warned
    if _gpu_warned:
        return
    _gpu_warned = True
    log.info(message)


def _number(value: str) -> Optional[float]:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _gb(mib: Optional[float]) -> Optional[float]:
    if mib is None:
        return None
    return round(mib / 1024.0, 1)


def parse_gpu_indexes(gpu_ids: str) -> Set[int]:
    found = set()
    for part in (gpu_ids or "").split(","):
        part = part.strip()
        if part.isdigit():
            found.add(int(part))
    return found


def training_pids_and_gpu_indexes() -> tuple:
    """PIDs and GPU indexes owned by a live training session."""
    from .class_command_executor import CommandExecutor

    pids = set()
    gpu_indexes = set(training_queue.running_gpu_indexes())
    for executor in CommandExecutor.live_instances():
        if not executor.is_running():
            continue
        gpu_indexes |= parse_gpu_indexes(getattr(executor, "active_gpu_ids", ""))
        process = executor.process
        if process is None or not getattr(process, "pid", None):
            continue
        pids.add(process.pid)
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                pids.add(child.pid)
        except (psutil.Error, OSError):
            pass
    return pids, gpu_indexes


def parse_gpu_status(
    gpu_csv: str,
    apps_csv: str,
    training_pids: Set[int],
    forced_indexes: Set[int],
) -> List[Dict[str, Any]]:
    """Turn nvidia-smi CSV into one status dict per GPU."""
    busy_uuids = set()
    for row in csv.reader(io.StringIO(apps_csv or "")):
        if len(row) < 2:
            continue
        uuid = row[0].strip()
        pid = _number(row[1])
        if uuid and pid is not None and int(pid) in training_pids:
            busy_uuids.add(uuid)

    gpus = []
    for row in csv.reader(io.StringIO(gpu_csv or "")):
        if len(row) < 7:
            continue
        index = _number(row[0])
        if index is None:
            continue
        uuid = row[1].strip()
        used = _number(row[3])
        total = _number(row[4])
        usage = _number(row[5])
        temperature = _number(row[6])
        state = (
            "TRAINING" if int(index) in forced_indexes or uuid in busy_uuids else "IDLE"
        )
        gpus.append(
            {
                "index": int(index),
                "name": row[2].strip(),
                "state": state,
                "vram_used_gb": _gb(used),
                "vram_total_gb": _gb(total),
                "usage_percent": None if usage is None else int(usage),
                "temperature_c": None if temperature is None else int(temperature),
            }
        )
    return gpus


def _default_runner(args: List[str]) -> str:
    completed = subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        timeout=2,
    )
    if completed.returncode != 0:
        raise OSError(completed.stderr.strip() or "nvidia-smi failed")
    return completed.stdout


def query_gpus(runner: Callable[[List[str]], str]) -> List[Dict[str, Any]]:
    try:
        gpu_csv = runner(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
        apps_csv = runner(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ]
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _warn_gpu_once(f"GPU status is unavailable ({exc}).")
        return []
    pids, forced = training_pids_and_gpu_indexes()
    return parse_gpu_status(gpu_csv, apps_csv, pids, forced)


def host_status() -> Dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
        "ram_used_gb": round(memory.used / (1024**3), 1),
        "ram_total_gb": round(memory.total / (1024**3), 1),
        "ram_percent": round(memory.percent, 1),
    }


def collect_system_status(
    runner: Optional[Callable[[List[str]], str]] = None,
) -> Dict[str, Any]:
    """Return host and GPU status, reused for one second across polls."""
    now = time.monotonic()
    with _cache_lock:
        cached = _cache["data"]
        if (
            runner is None
            and cached is not None
            and now - _cache["at"] < _CACHE_SECONDS
        ):
            return cached
    status = host_status()
    status["gpus"] = query_gpus(runner or _default_runner)
    if runner is None:
        with _cache_lock:
            _cache["at"] = time.monotonic()
            _cache["data"] = status
    return status
