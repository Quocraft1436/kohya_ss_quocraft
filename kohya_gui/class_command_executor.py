import collections
import subprocess
import sys
import threading
import time
import weakref
from typing import Deque, List, Optional, TextIO, Tuple

import gradio as gr
import psutil

from .class_training_queue import training_queue
from .common_gui import output_message
from .custom_logging import setup_logging

# Set up logging
log = setup_logging()

# How many trailing log lines to attach to a failure summary.
_DEFAULT_LOG_TAIL_LINES = 40


def _can_share_gpu(live, gpu_ids: str, multi_gpu: bool) -> bool:
    """True when a new single-GPU command can run beside the live sessions."""
    new_gpu = _one_gpu_index(gpu_ids, multi_gpu)
    if new_gpu is None:
        return False
    for session in live:
        old_gpu = _one_gpu_index(session.gpu_ids, session.multi_gpu)
        if old_gpu is None or old_gpu == new_gpu:
            return False
    return True


def _one_gpu_index(gpu_ids: str, multi_gpu: bool):
    """The only GPU index a command may share, or None when it needs the machine."""
    if multi_gpu:
        return None
    parts = [part.strip() for part in (gpu_ids or "").split(",") if part.strip()]
    if len(parts) != 1 or not parts[0].isdigit():
        return None
    return int(parts[0])


def gpu_ids_from_command(run_cmd) -> str:
    """Return the ``--gpu_ids`` value from an accelerate argv list."""
    if not isinstance(run_cmd, (list, tuple)):
        return ""
    for index, part in enumerate(run_cmd):
        if str(part) == "--gpu_ids" and index + 1 < len(run_cmd):
            return str(run_cmd[index + 1]).strip("'\"")
    return ""


class _TrainSession:
    """One live subprocess started by a CommandExecutor."""

    def __init__(
        self, process, gpu_ids: str, multi_gpu: bool, output_lines, tee_thread
    ):
        self.process = process
        self.gpu_ids = gpu_ids
        self.multi_gpu = multi_gpu
        self.stopped_by_user = False
        self.output_lines = output_lines
        self.tee_thread = tee_thread


def tail_lines(text: Optional[str], max_lines: int = _DEFAULT_LOG_TAIL_LINES) -> str:
    """Return the last ``max_lines`` lines of ``text`` (empty-safe)."""
    if not text:
        return ""
    lines = text.splitlines()
    if max_lines <= 0:
        return ""
    return "\n".join(lines[-max_lines:])


def read_log_tail(path: str, max_lines: int = _DEFAULT_LOG_TAIL_LINES) -> str:
    """Read the last ``max_lines`` lines from a log file; empty if missing."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return tail_lines(f.read(), max_lines=max_lines)
    except OSError:
        return ""


def drain_stream_to_buffer(
    stream: TextIO,
    buffer: Deque[str],
    *,
    dest: Optional[TextIO] = None,
) -> None:
    """Read lines from ``stream`` into ``buffer``, optionally echoing to ``dest``.

    Used to tee subprocess output so a short failure tail is available without
    hiding live console logs. Safe to call on a background thread.
    """
    try:
        for line in iter(stream.readline, ""):
            if dest is not None:
                try:
                    dest.write(line)
                    dest.flush()
                except OSError:
                    pass
            buffer.append(line.rstrip("\n\r"))
    except (OSError, ValueError):
        # Stream closed underfoot (process exit) — ignore.
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def summarize_training_end(
    returncode: Optional[int],
    *,
    user_stopped: bool = False,
    log_tail: str = "",
) -> Tuple[str, str]:
    """Build a (level, message) pair for end-of-training status.

    Levels: ``info`` or ``error``. User-initiated stop is always reported
    as cancelled (info), even when the OS exit code is non-zero.
    """
    if user_stopped:
        return "info", "Training was stopped by the user."

    if returncode is None:
        return "info", "Training has ended."

    if returncode == 0:
        return "info", "Training has ended successfully (exit code 0)."

    msg = f"Training failed with exit code {returncode}."
    if log_tail and log_tail.strip():
        msg = f"{msg}\n\nLast log lines:\n{log_tail.strip()}"
    return "error", msg


class CommandExecutor:
    """
    A class to execute and manage commands.
    """

    def __init__(self, headless: bool = False):
        """
        Initialize the CommandExecutor.
        """
        self.headless = headless
        self.process = None
        self.active_gpu_ids = ""
        self._stopped_by_user = False
        self._output_lines: Deque[str] = collections.deque(
            maxlen=_DEFAULT_LOG_TAIL_LINES
        )
        self._tee_thread: Optional[threading.Thread] = None
        self._sessions: List[_TrainSession] = []
        self._session_lock = threading.Lock()
        self._alive = weakref.ref(self)
        CommandExecutor._instances.append(self._alive)

        with gr.Row():
            self.button_run = gr.Button("Start training", variant="primary")

            self.button_stop_training = gr.Button(
                "Stop training",
                visible=self.process is not None or headless,
                variant="stop",
            )

        # The queue list itself lives in the page overlay, not in this tab.
        with gr.Row():
            self.button_add_queue = gr.Button("Add queue")

    _instances: List[weakref.ReferenceType] = []

    @classmethod
    def live_instances(cls) -> List["CommandExecutor"]:
        alive = []
        kept = []
        for ref in cls._instances:
            executor = ref()
            if executor is not None:
                alive.append(executor)
                kept.append(ref)
        cls._instances = kept
        return alive

    def bind_queue(self, train_fn, field_map, tab_label: str) -> None:
        """Snapshot the current form into the shared queue.

        ``field_map`` maps parameter names to the Gradio components passed as
        a set to the click handler. Gradio then delivers one dict keyed by
        those components, same as Start training.
        """
        output_comp = field_map.get("output_name")
        gpu_comp = field_map.get("gpu_ids")
        multi_comp = field_map.get("multi_gpu")
        training_queue.register_tab(tab_label, train_fn, field_map, self)

        def _add(data: dict):
            if not isinstance(data, dict):
                log.error("Add queue expected the current form values.")
                return None
            gpu_ids = "" if gpu_comp is None else data.get(gpu_comp, "")
            multi_gpu = False if multi_comp is None else bool(data.get(multi_comp))
            output_name = "" if output_comp is None else data.get(output_comp, "")
            fields = {
                name: data[comp] for name, comp in field_map.items() if comp in data
            }
            message = training_queue.add(
                tab=tab_label,
                output_name="" if output_name is None else str(output_name),
                gpu_ids="" if gpu_ids is None else str(gpu_ids),
                multi_gpu=multi_gpu,
                train_fn=train_fn,
                payload=data,
                executor=self,
                fields=fields,
            )
            log.info(message)

        self.button_add_queue.click(
            _add,
            inputs=set(field_map.values()),
            show_progress="hidden",
        )

    def blocks_new_training(self) -> bool:
        """True when this executor is busy or the shared queue holds the GPU.

        Queue workers may start a second single-GPU job on a free GPU. The
        queue decides which jobs may overlap; a direct Start training click
        still waits.
        """
        if training_queue.in_runner_thread():
            return False
        return self.is_running() or training_queue.direct_start_blocked()

    def _live_sessions(self) -> List[_TrainSession]:
        with self._session_lock:
            sessions = list(self._sessions)
        return [
            session
            for session in sessions
            if session.process is not None and session.process.poll() is None
        ]

    def _refresh_active_gpu_ids(self) -> None:
        indexes = []
        for session in self._live_sessions():
            for part in (session.gpu_ids or "").split(","):
                part = part.strip()
                if part.isdigit() and part not in indexes:
                    indexes.append(part)
        self.active_gpu_ids = ",".join(indexes)

    def execute_command(self, run_cmd: str, **kwargs):
        """
        Execute a command if no other command is currently running.

        Parameters:
        - run_cmd (str): The command to execute.
        - **kwargs: Additional keyword arguments to pass to subprocess.Popen.
        """
        in_queue = training_queue.in_runner_thread()
        gpu_ids = gpu_ids_from_command(run_cmd)
        multi_gpu = isinstance(run_cmd, (list, tuple)) and any(
            str(part) == "--multi_gpu" for part in run_cmd
        )
        live = self._live_sessions()
        if live and not in_queue:
            log.info("The command is already running. Please wait for it to finish.")
            return
        if live and in_queue and not _can_share_gpu(live, gpu_ids, multi_gpu):
            log.error(
                "Queue job GPUs overlap a training session that is already running."
            )
            return

        # The queue runner already holds the gate. A direct Start training
        # click takes it so a second session cannot start underneath the queue.
        release_gate = False
        if not in_queue:
            if not training_queue.acquire_direct():
                log.error(
                    "The training queue or another training session is already running."
                )
                return
            release_gate = True

        try:
            # Reconstruct the safe command string for display
            command_to_run = " ".join(run_cmd)
            log.info(f"Executing command: {command_to_run}")

            if not live:
                self._stopped_by_user = False
            output_lines: Deque[str] = collections.deque(maxlen=_DEFAULT_LOG_TAIL_LINES)
            self._output_lines = output_lines
            self._tee_thread = None

            # Tee child stdout/stderr into a ring buffer (and the console) so
            # failure summaries can include a traceback tail. Skip if the
            # caller already redirected either stream.
            tee_output = "stdout" not in kwargs and "stderr" not in kwargs
            popen_kwargs = dict(kwargs)
            if tee_output:
                popen_kwargs["stdout"] = subprocess.PIPE
                popen_kwargs["stderr"] = subprocess.STDOUT
                popen_kwargs.setdefault("text", True)
                popen_kwargs.setdefault("encoding", "utf-8")
                popen_kwargs.setdefault("errors", "replace")
                # Line-buffered text mode when supported.
                popen_kwargs.setdefault("bufsize", 1)

            # Execute the command securely
            process = subprocess.Popen(run_cmd, **popen_kwargs)
            log.debug("Command executed.")
            tee_thread = None
            if tee_output and process.stdout is not None:
                tee_thread = threading.Thread(
                    target=drain_stream_to_buffer,
                    args=(process.stdout, output_lines),
                    kwargs={"dest": sys.stdout},
                    name="command-executor-tee",
                    daemon=True,
                )
                tee_thread.start()
            session = _TrainSession(
                process, gpu_ids, multi_gpu, output_lines, tee_thread
            )
            with self._session_lock:
                self._sessions.append(session)
            self.process = process
            self._tee_thread = tee_thread
            self._refresh_active_gpu_ids()
            if in_queue:
                training_queue.note_session(session)
        except Exception:
            if release_gate:
                training_queue.release_direct()
            raise

        if release_gate:
            self._watch_training_gate()

    def _watch_training_gate(self) -> None:
        """Release the shared gate when a direct (non-queue) process exits."""
        process = self.process

        def _release() -> None:
            try:
                if process is not None:
                    process.wait()
            finally:
                training_queue.release_direct()

        threading.Thread(
            target=_release,
            name="training-gate-watch",
            daemon=True,
        ).start()

    def kill_command(self):
        """
        Kill every command this executor is running, and their child processes.
        """
        live = self._live_sessions()
        if not live and self.process is not None and self.process.poll() is None:
            self._kill_process(self.process)
            self._stopped_by_user = True
        elif live:
            for session in live:
                session.stopped_by_user = True
                self._kill_process(session.process)
            self._stopped_by_user = True
        else:
            self.process = None
            log.info("There is no running process to kill.")

        return gr.Button(visible=True), gr.Button(visible=False or self.headless)

    def kill_session(self, process) -> None:
        """Kill one session and leave a different GPU's session running."""
        with self._session_lock:
            sessions = list(self._sessions)
        matched = [session for session in sessions if session.process is process]
        if not matched:
            return
        for session in matched:
            session.stopped_by_user = True
            self._kill_process(session.process)
        self._stopped_by_user = any(
            session.stopped_by_user for session in self._live_sessions()
        ) or any(session.stopped_by_user for session in matched)
        self._refresh_active_gpu_ids()

    def _kill_process(self, process) -> None:
        if process is None:
            return
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
            log.info("The running process has been terminated.")
        except psutil.NoSuchProcess:
            log.info(
                "The process does not exist. It might have terminated before the kill command was issued."
            )
        except Exception as e:
            log.info(f"Error when terminating process: {e}")

    def _join_tee(self, timeout: float = 2.0) -> None:
        thread = self._tee_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _collect_log_tail(self) -> str:
        """Prefer teed process lines; fall back to GUI setup.log."""
        self._join_tee()
        if self._output_lines:
            return "\n".join(self._output_lines)
        # custom_logging writes the GUI log here (cwd-relative).
        return read_log_tail("setup.log", max_lines=_DEFAULT_LOG_TAIL_LINES)

    def wait_for_training_to_end(self):
        while self.is_running():
            time.sleep(1)
            log.debug("Waiting for training to end...")

        returncode: Optional[int] = None
        if self.process is not None:
            # Ensure returncode is populated after the process has exited.
            returncode = self.process.poll()
            if returncode is None:
                returncode = self.process.returncode

        include_tail = returncode not in (None, 0) and not self._stopped_by_user
        log_tail = self._collect_log_tail() if include_tail else ""
        level, message = summarize_training_end(
            returncode,
            user_stopped=self._stopped_by_user,
            log_tail=log_tail,
        )

        if level == "error":
            log.error(message)
            output_message(msg=message, title="Training failed", headless=self.headless)
        else:
            log.info(message)

        return gr.Button(visible=True), gr.Button(visible=False or self.headless)

    def is_running(self):
        """
        Check if a command is currently running.

        Returns:
        - bool: True if a command is running, False otherwise.
        """
        if self._live_sessions():
            return True
        return self.process is not None and self.process.poll() is None
