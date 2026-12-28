"""Shared training queue.

Jobs are snapshots of a training tab's form (including GPU IDs and Multi GPU).
A job with Multi GPU off and a single GPU id can run beside another job pinned
to a different GPU. Every other job keeps the machine to itself.
"""

import copy
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .custom_logging import setup_logging

log = setup_logging()

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

_FINISHED = {STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED}


def _copy_value(value: Any) -> Any:
    """Copy a form value without copying Gradio component keys."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


@dataclass
class QueueJob:
    tab: str
    output_name: str
    gpu_ids: str
    multi_gpu: bool
    status: str
    train_fn: Callable
    payload: Dict[Any, Any]
    executor: Any
    # JSON-safe form snapshot keyed by parameter name. Export writes this.
    # Import rebuilds ``payload`` from the live tab's components.
    fields: Dict[str, Any] = None
    # Subprocess this job started. Parallel jobs on one tab do not share it.
    process: Any = None


class TrainingQueue:
    """In-memory queue shared by every training tab."""

    def __init__(self, poll_seconds: float = 0.5):
        self.poll_seconds = poll_seconds
        self._jobs: List[QueueJob] = []
        self._tabs: Dict[str, Tuple[Callable, Dict[str, Any], Any]] = {}
        self._lock = threading.Lock()
        self._gate = threading.Lock()
        self._stop = threading.Event()
        self._runner: Optional[threading.Thread] = None
        self._halt_new = False
        self._tls = threading.local()

    def in_runner_thread(self) -> bool:
        return bool(getattr(self._tls, "active", False))

    def note_session(self, session) -> None:
        """Remember the subprocess the current queue worker just started."""
        self._tls.session = session
        self._tls.process = getattr(session, "process", None)

    def note_process(self, process) -> None:
        """Remember a subprocess when the caller has no session object."""
        self._tls.process = process

    def direct_start_blocked(self) -> bool:
        """True when a direct Start training click must be refused."""
        return self._gate.locked() and not self.in_runner_thread()

    def acquire_direct(self) -> bool:
        return self._gate.acquire(blocking=False)

    def release_direct(self) -> None:
        try:
            self._gate.release()
        except RuntimeError:
            pass

    def running_gpu_indexes(self) -> set:
        """GPU indexes named on the job that is training right now."""
        found = set()
        with self._lock:
            for job in self._jobs:
                if job.status != STATUS_RUNNING:
                    continue
                for part in (job.gpu_ids or "").split(","):
                    part = part.strip()
                    if part.isdigit():
                        found.add(int(part))
        return found

    def rows(self) -> List[List[Any]]:
        with self._lock:
            return [
                [
                    index + 1,
                    job.tab,
                    job.output_name,
                    job.gpu_ids,
                    "true" if job.multi_gpu else "false",
                    job.status,
                ]
                for index, job in enumerate(self._jobs)
            ]

    def register_tab(
        self,
        tab: str,
        train_fn: Callable,
        field_map: Dict[str, Any],
        executor: Any,
    ) -> None:
        """Remember how to rebuild a job for this tab after an import."""
        self._tabs[str(tab)] = (train_fn, dict(field_map), executor)

    def add(
        self,
        *,
        tab: str,
        output_name: str,
        gpu_ids: str,
        multi_gpu: bool,
        train_fn: Callable,
        payload: Dict[Any, Any],
        executor: Any,
        fields: Optional[Dict[str, Any]] = None,
    ) -> str:
        name = (output_name or "").strip() or "(no name)"
        gpus = (gpu_ids or "").strip()
        job = QueueJob(
            tab=tab,
            output_name=name,
            gpu_ids=gpus,
            multi_gpu=bool(multi_gpu),
            status=STATUS_QUEUED,
            train_fn=train_fn,
            payload={key: _copy_value(value) for key, value in payload.items()},
            executor=executor,
            fields=_json_fields(fields),
        )
        with self._lock:
            self._jobs.append(job)
            position = len(self._jobs)
        return (
            f"Added to queue #{position}: {tab} / {name} "
            f"(GPU IDs: {gpus or 'default'}, Multi GPU: "
            f"{'true' if job.multi_gpu else 'false'})"
        )

    def remove(self, row_number: Any) -> str:
        index = _row_index(row_number)
        with self._lock:
            if index < 0 or index >= len(self._jobs):
                return "Queue row is out of range."
            job = self._jobs[index]
            if job.status == STATUS_RUNNING:
                return "Can't remove the job that is training."
            del self._jobs[index]
        return f"Removed queue row {index + 1}."

    def move(self, row_number: Any, delta: int) -> str:
        index = _row_index(row_number)
        with self._lock:
            target = index + delta
            if index < 0 or index >= len(self._jobs):
                return "Queue row is out of range."
            if target < 0 or target >= len(self._jobs):
                return "That row can't move further."
            current = self._jobs[index]
            other = self._jobs[target]
            if STATUS_RUNNING in (current.status, other.status):
                return "Can't reorder a job that is training."
            self._jobs[index], self._jobs[target] = other, current
        return f"Moved queue row {index + 1}."

    def clear_finished(self) -> str:
        with self._lock:
            before = len(self._jobs)
            self._jobs = [job for job in self._jobs if job.status not in _FINISHED]
            removed = before - len(self._jobs)
        return f"Cleared {removed} finished queue job(s)."

    def export_document(self) -> Dict[str, Any]:
        """JSON-safe snapshot of the job list. Status is recorded, not replayed."""
        with self._lock:
            jobs = [
                {
                    "tab": job.tab,
                    "output_name": job.output_name,
                    "gpu_ids": job.gpu_ids,
                    "multi_gpu": job.multi_gpu,
                    "status": job.status,
                    "fields": dict(job.fields or {}),
                }
                for job in self._jobs
            ]
        return {"version": 1, "jobs": jobs}

    def import_jobs(self, document: Any) -> str:
        """Append jobs from a queue export or from saved training configs.

        A version-1 export keeps each job's tab. A saved GUI config (flat JSON
        from Configuration) is one job; the tab is chosen by which open form
        shares its field names. Several files may arrive as ``{"files": [...]}``.
        Every imported job is queued. A tab that is not open is skipped. Fields
        the file does not contain are filled from the current value of that widget.
        """
        specs, skipped, fatal = self._expand_import(document, "")
        if fatal:
            return fatal
        if len(specs) > 500:
            return "Queue file has more than 500 jobs."
        if not specs and not skipped:
            return "Queue file has no jobs."

        added = 0
        filled_current = False
        for spec in specs:
            tab = spec["tab"]
            binding = self._tabs.get(tab)
            if binding is None:
                skipped.append(
                    f"{spec['label']} tab {tab or '(blank)'} is not in this GUI"
                )
                continue
            raw_fields = spec["fields"]
            item = spec["item"]
            train_fn, field_map, executor = binding
            payload: Dict[Any, Any] = {}
            named: Dict[str, Any] = {}
            for name, comp in field_map.items():
                if name in raw_fields:
                    value = raw_fields[name]
                else:
                    value = getattr(comp, "value", None)
                    filled_current = True
                payload[comp] = value
                named[name] = value
            output_name = _import_text(item, named, "output_name")
            if not output_name.strip() and spec.get("source_name"):
                output_name = str(spec["source_name"]).rsplit(".", 1)[0]
            gpu_ids = _import_text(item, named, "gpu_ids")
            if "multi_gpu" in named:
                multi_gpu = bool(named["multi_gpu"])
            else:
                multi_gpu = bool(item.get("multi_gpu"))
            self.add(
                tab=tab,
                output_name=output_name,
                gpu_ids=gpu_ids,
                multi_gpu=multi_gpu,
                train_fn=train_fn,
                payload=payload,
                executor=executor,
                fields=named,
            )
            added += 1

        message = f"Imported {added} job(s) as queued."
        if filled_current and added:
            message += " Missing fields were filled from the current form."
        if skipped:
            message += " Skipped " + "; ".join(skipped) + "."
        return message

    def _expand_import(
        self, document: Any, label: str
    ) -> Tuple[List[Dict[str, Any]], List[str], Optional[str]]:
        """Turn one posted body into job specs, skip notes, and a fatal error."""
        if isinstance(document, list):
            specs: List[Dict[str, Any]] = []
            skipped: List[str] = []
            for index, item in enumerate(document, start=1):
                child_label = label or f"#{index}"
                child_specs, child_skips, fatal = self._expand_import(item, child_label)
                if fatal:
                    skipped.append(f"{child_label}: {fatal}")
                else:
                    specs.extend(child_specs)
                    skipped.extend(child_skips)
            return specs, skipped, None
        if not isinstance(document, dict):
            if label:
                return [], [f"{label} is not valid JSON"], None
            return [], [], "Queue file is not valid JSON."
        files = document.get("files")
        if (
            isinstance(files, list)
            and "jobs" not in document
            and "version" not in document
        ):
            specs = []
            skipped = []
            for entry in files:
                if not isinstance(entry, dict):
                    skipped.append("one selected file is not a JSON object")
                    continue
                name = str(entry.get("name") or "file")
                if entry.get("error"):
                    skipped.append(f"{name} is not valid JSON")
                    continue
                inner = entry["document"] if "document" in entry else entry
                child_specs, child_skips, fatal = self._expand_import(inner, name)
                if fatal:
                    skipped.append(f"{name}: {fatal}")
                    continue
                for spec in child_specs:
                    spec.setdefault("source_name", name)
                specs.extend(child_specs)
                skipped.extend(child_skips)
            return specs, skipped, None
        if "version" in document or "jobs" in document:
            if document.get("version") != 1:
                return [], [], "Queue file is not a version 1 job list."
            incoming = document.get("jobs")
            if not isinstance(incoming, list):
                return [], [], "Queue file has no jobs list."
            specs = []
            skipped = []
            for index, item in enumerate(incoming, start=1):
                prefix = f"{label} #{index}" if label else f"#{index}"
                if not isinstance(item, dict):
                    skipped.append(f"{prefix} is not a job")
                    continue
                raw_fields = item.get("fields")
                if not isinstance(raw_fields, dict):
                    skipped.append(f"{prefix} has no fields")
                    continue
                specs.append(
                    {
                        "tab": str(item.get("tab") or "").strip(),
                        "fields": raw_fields,
                        "item": item,
                        "label": prefix,
                        "source_name": label,
                    }
                )
            return specs, skipped, None
        fields = _normalize_saved_config(document)
        tab = self._match_config_tab(fields)
        prefix = label or "config"
        if tab is None:
            return [], [f"{prefix} does not match an open training tab"], None
        return (
            [
                {
                    "tab": tab,
                    "fields": fields,
                    "item": {},
                    "label": prefix,
                    "source_name": label,
                }
            ],
            [],
            None,
        )

    def _match_config_tab(self, fields: Dict[str, Any]) -> Optional[str]:
        """Pick the open tab whose form shares the most names with a saved config."""
        with self._lock:
            tabs = {
                name: set(field_map) for name, (_, field_map, _) in self._tabs.items()
            }
        scored = []
        for tab, names in tabs.items():
            overlap = sum(1 for key in names if key in fields)
            bonus = 0
            for marker in _TAB_MARKERS.get(tab, ()):
                if marker in fields and marker in names:
                    bonus = 100
                    break
            scored.append((overlap + bonus, overlap, tab))
        scored.sort(reverse=True)
        if not scored or scored[0][1] < _MIN_CONFIG_MATCH:
            return None
        if len(scored) > 1 and scored[0][0] == scored[1][0]:
            return None
        return scored[0][2]

    def start(self) -> Tuple[bool, str]:
        with self._lock:
            if self._runner is not None and self._runner.is_alive():
                return False, "Training queue is already running."
            if self._gate.locked():
                return False, "A training session is already running."
            if not any(job.status == STATUS_QUEUED for job in self._jobs):
                return False, "Training queue is empty."
            self._stop.clear()
            self._runner = threading.Thread(
                target=self._run_loop,
                name="training-queue",
                daemon=True,
            )
            self._runner.start()
        return True, "Training queue started."

    def request_stop(self) -> str:
        self._stop.set()
        self._kill_running()
        return "Stopping the training queue."

    def reset(self) -> None:
        """Stop the runner and drop every job. Used by tests."""
        self._stop.set()
        runner = self._runner
        if (
            runner is not None
            and runner.is_alive()
            and threading.current_thread() is not runner
        ):
            runner.join(timeout=3)
        with self._lock:
            self._jobs.clear()
            self._tabs.clear()
            self._runner = None
        self._stop.clear()
        self._tls.active = False
        if self._gate.locked():
            self.release_direct()

    def _claim_next_compatible(self) -> Optional[QueueJob]:
        """Claim the next job whose GPU is free.

        Single-GPU jobs (Multi GPU off, one id) start beside a job on another
        GPU. A multi-GPU job, a blank GPU id, or several ids waits until the
        machine is idle, and later jobs wait behind it.
        """
        with self._lock:
            if self._halt_new:
                return None
            running = [job for job in self._jobs if job.status == STATUS_RUNNING]
            busy = set()
            for job in running:
                gpu = _parallel_gpu(job)
                if gpu is None:
                    return None
                busy.add(gpu)
            for job in self._jobs:
                if job.status != STATUS_QUEUED:
                    continue
                gpu = _parallel_gpu(job)
                if gpu is None:
                    if running:
                        return None
                elif gpu in busy:
                    return None
                job.status = STATUS_RUNNING
                return job
        return None

    def _set_status(self, job: QueueJob, status: str) -> None:
        with self._lock:
            job.status = status

    def _run_loop(self) -> None:
        self._tls.active = True
        if not self._gate.acquire(blocking=False):
            log.error("A training session is already running.")
            self._tls.active = False
            return
        workers: List[threading.Thread] = []
        self._halt_new = False
        try:
            while not self._stop.is_set() and not self._halt_new:
                self._reap(workers)
                if self._halt_new or self._stop.is_set():
                    break
                job = self._claim_next_compatible()
                if job is None:
                    queued = any(item.status == STATUS_QUEUED for item in self._jobs)
                    if not queued and not workers:
                        break
                    if queued and not workers:
                        break
                    time.sleep(self.poll_seconds)
                    continue
                worker = threading.Thread(
                    target=self._worker,
                    args=(job,),
                    name="training-queue-job",
                    daemon=True,
                )
                workers.append(worker)
                worker.start()
            if self._stop.is_set():
                self._kill_running()
            while workers:
                self._reap(workers)
                if workers:
                    time.sleep(self.poll_seconds)
        finally:
            self._tls.active = False
            self._halt_new = False
            self.release_direct()

    def _reap(self, workers: List[threading.Thread]) -> None:
        alive = []
        for worker in workers:
            if worker.is_alive():
                alive.append(worker)
            else:
                worker.join(timeout=0)
        workers[:] = alive

    def _worker(self, job: QueueJob) -> None:
        self._tls.active = True
        self._tls.process = None
        self._tls.session = None
        try:
            self._execute_job(job)
        finally:
            self._tls.active = False
            self._tls.process = None
            self._tls.session = None

    def _kill_running(self) -> None:
        with self._lock:
            running = [job for job in self._jobs if job.status == STATUS_RUNNING]
        for job in running:
            self._kill_job(job)

    def _kill_job(self, job: QueueJob) -> None:
        process = job.process
        killer = getattr(job.executor, "kill_session", None)
        try:
            if process is not None and callable(killer):
                killer(process)
            else:
                job.executor.kill_command()
        except Exception:
            log.exception("Failed to stop the running queue job")

    def _execute_job(self, job: QueueJob) -> None:
        gpu = _parallel_gpu(job)
        with self._lock:
            others = [
                other.output_name
                for other in self._jobs
                if other is not job
                and other.status == STATUS_RUNNING
                and _parallel_gpu(other) is not None
            ]
        if gpu is not None and others:
            log.info(
                "Queue training %s / %s in parallel on GPU %s (alongside %s)",
                job.tab,
                job.output_name,
                gpu,
                ", ".join(others),
            )
        else:
            log.info(
                "Queue training %s / %s (GPU IDs: %s, Multi GPU: %s)",
                job.tab,
                job.output_name,
                job.gpu_ids or "default",
                "true" if job.multi_gpu else "false",
            )
        before = getattr(job.executor, "process", None)
        self._tls.process = None
        self._tls.session = None
        try:
            job.train_fn(job.payload)
        except Exception:
            log.exception("Queue job failed before training started")
            self._finish(job, STATUS_FAILED)
            return

        process = getattr(self._tls, "process", None)
        if process is None:
            current = getattr(job.executor, "process", None)
            if current is not None and current is not before:
                process = current
        job.process = process
        if process is None or process is before:
            log.error(
                "Queue job did not start: %s / %s. See the log above.",
                job.tab,
                job.output_name,
            )
            self._finish(job, STATUS_FAILED)
            return

        while process.poll() is None:
            if self._stop.is_set():
                self._kill_job(job)
                break
            time.sleep(self.poll_seconds)

        session = getattr(self._tls, "session", None)
        user_stopped = self._stop.is_set() or (
            session is not None and getattr(session, "stopped_by_user", False)
        )
        if session is None and getattr(job.executor, "_stopped_by_user", False):
            user_stopped = True
        if user_stopped:
            self._finish(job, STATUS_CANCELLED)
            log.info("Queue job cancelled: %s / %s", job.tab, job.output_name)
            return

        returncode = process.poll()
        if returncode is None:
            returncode = getattr(process, "returncode", None)
        if returncode not in (0, None):
            self._finish(job, STATUS_FAILED)
            log.error(
                "Queue job failed: %s / %s (exit code %s). Remaining jobs stay queued.",
                job.tab,
                job.output_name,
                returncode,
            )
            return

        self._set_status(job, STATUS_DONE)
        log.info("Queue job finished: %s / %s", job.tab, job.output_name)

    def _finish(self, job: QueueJob, status: str) -> None:
        with self._lock:
            job.status = status
            if status != STATUS_DONE:
                self._halt_new = True


def _parallel_gpu(job: QueueJob) -> Optional[int]:
    """GPU index a job may share, or None when the job needs the machine alone."""
    if job.multi_gpu:
        return None
    parts = [part.strip() for part in (job.gpu_ids or "").split(",") if part.strip()]
    if len(parts) != 1 or not parts[0].isdigit():
        return None
    return int(parts[0])


def _row_index(row_number: Any) -> int:
    try:
        return int(row_number) - 1
    except (TypeError, ValueError):
        return -1


def _jsonable(value: Any) -> Any:
    """Reduce a form value to something ``json.dumps`` can write."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(value)


def _json_fields(fields: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not fields:
        return {}
    return {str(key): _jsonable(value) for key, value in fields.items()}


def _import_text(item: Dict[str, Any], fields: Dict[str, Any], key: str) -> str:
    if key in fields and fields[key] is not None:
        return str(fields[key])
    value = item.get(key)
    if value is None:
        return ""
    return str(value)


# A saved config must share at least this many field names with one open tab.
_MIN_CONFIG_MATCH = 5

# Keys that belong to one training tab. They break a tie with a shared form.
_TAB_MARKERS = {
    "LoRA": ("LoRA_type",),
    "Textual Inversion": ("num_vectors_per_token", "token_string"),
    "Anima LLLite": ("lllite_mlp_dim", "conditioning_data_dir"),
    "Finetune": ("image_folder", "train_dir"),
    "LECO": ("prompts_file",),
}


def _normalize_saved_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the same renames the GUI uses when it loads a config file."""
    data = dict(raw)
    if data.get("LoRA_type") == "LoCon":
        data["LoRA_type"] = "LyCORIS/LoCon"
    xformers = data.get("xformers")
    if isinstance(xformers, bool):
        data["xformers"] = "xformers" if xformers else "none"
    return data


training_queue = TrainingQueue()
