"""Shared training queue: snapshot, order, stop, and GPU sharing."""

import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

from kohya_gui import class_command_executor as ce
from kohya_gui.class_training_queue import training_queue


class FakeProc:
    def __init__(self, code=0, running=False):
        self._running = running
        self._code = code
        self.returncode = None if running else code

    def poll(self):
        if self._running:
            return None
        self.returncode = self._code
        return self._code

    def finish(self, code=None):
        if code is not None:
            self._code = code
        self._running = False
        self.returncode = self._code


class FakeExecutor:
    def __init__(self):
        self.process = None
        self._stopped_by_user = False

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def kill_command(self):
        self._stopped_by_user = True
        if self.process is not None:
            self.process.finish()
        return None, None


class TestTrainingQueue(unittest.TestCase):
    def setUp(self):
        training_queue.reset()
        training_queue.poll_seconds = 0.01

    def tearDown(self):
        training_queue.reset()

    def _add(self, executor, train_fn, name="model", gpus="1", multi=False, tab="LoRA"):
        return training_queue.add(
            tab=tab,
            output_name=name,
            gpu_ids=gpus,
            multi_gpu=multi,
            train_fn=train_fn,
            payload={"output": name, "gpu_ids": gpus, "multi_gpu": multi},
            executor=executor,
        )

    def test_add_records_gpu_ids_and_multi_gpu(self):
        executor = FakeExecutor()
        message = self._add(executor, lambda payload: None, gpus="1", multi=True)
        self.assertIn("GPU IDs: 1", message)
        self.assertIn("Multi GPU: true", message)
        self.assertEqual(
            training_queue.rows(),
            [[1, "LoRA", "model", "1", "true", "queued"]],
        )

    def test_blank_gpu_ids_show_as_empty_and_multi_false(self):
        self._add(FakeExecutor(), lambda payload: None, gpus="", multi=False)
        row = training_queue.rows()[0]
        self.assertEqual(row[3], "")
        self.assertEqual(row[4], "false")

    def test_payload_is_copied(self):
        executor = FakeExecutor()
        payload = {"tags": ["a"]}

        def train_fn(received):
            self.received = received

        training_queue.add(
            tab="LoRA",
            output_name="model",
            gpu_ids="1",
            multi_gpu=False,
            train_fn=train_fn,
            payload=payload,
            executor=executor,
        )
        payload["tags"].append("b")
        stored = training_queue._jobs[0].payload
        self.assertEqual(stored["tags"], ["a"])

    def test_runs_jobs_in_order_and_marks_done(self):
        seen = []
        executors = [FakeExecutor(), FakeExecutor()]

        def make_fn(index, executor):
            def _train(payload):
                seen.append(payload["output"])
                executor.process = FakeProc(code=0, running=False)
                executor._stopped_by_user = False

            return _train

        self._add(executors[0], make_fn(0, executors[0]), name="first")
        self._add(
            executors[1],
            make_fn(1, executors[1]),
            name="second",
            gpus="0,1",
            multi=True,
        )
        ok, message = training_queue.start()
        self.assertTrue(ok, message)
        training_queue._runner.join(timeout=3)
        self.assertEqual(seen, ["first", "second"])
        self.assertEqual(
            [row[5] for row in training_queue.rows()],
            ["done", "done"],
        )
        self.assertFalse(training_queue._gate.locked())

    def test_failure_leaves_the_rest_queued(self):
        executor = FakeExecutor()

        def fail(payload):
            executor.process = FakeProc(code=1, running=False)

        def should_not_run(payload):
            raise AssertionError("second job should stay queued")

        self._add(executor, fail, name="bad")
        self._add(FakeExecutor(), should_not_run, name="next")
        training_queue.start()
        training_queue._runner.join(timeout=3)
        self.assertEqual(
            [row[5] for row in training_queue.rows()],
            ["failed", "queued"],
        )

    def test_job_that_does_not_start_is_failed(self):
        self._add(FakeExecutor(), lambda payload: None, name="skipped")
        training_queue.start()
        training_queue._runner.join(timeout=3)
        self.assertEqual(training_queue.rows()[0][5], "failed")

    def test_stop_cancels_the_running_job(self):
        executor = FakeExecutor()
        started = threading.Event()

        def _train(payload):
            executor.process = FakeProc(code=0, running=True)
            executor._stopped_by_user = False
            started.set()

        self._add(executor, _train, name="live")
        self._add(FakeExecutor(), lambda payload: None, name="later")
        training_queue.start()
        self.assertTrue(started.wait(timeout=3))
        training_queue.request_stop()
        training_queue._runner.join(timeout=3)
        statuses = [row[5] for row in training_queue.rows()]
        self.assertEqual(statuses[0], "cancelled")
        self.assertEqual(statuses[1], "queued")

    def test_remove_move_and_clear(self):
        self._add(FakeExecutor(), lambda payload: None, name="a", gpus="1")
        self._add(FakeExecutor(), lambda payload: None, name="b", gpus="0")
        training_queue._jobs[0].status = "done"
        self.assertIn("Moved", training_queue.move(2, -1))
        self.assertEqual(training_queue.rows()[0][2], "b")
        self.assertIn("Removed", training_queue.remove(1))
        self.assertEqual(training_queue.rows()[0][2], "a")
        self.assertIn("Cleared 1", training_queue.clear_finished())
        self.assertEqual(training_queue.rows(), [])

    def test_cannot_remove_running_job(self):
        self._add(FakeExecutor(), lambda payload: None)
        training_queue._jobs[0].status = "running"
        self.assertIn("Can't remove", training_queue.remove(1))
        self.assertEqual(len(training_queue.rows()), 1)

    def test_start_rejects_empty_or_second_runner(self):
        ok, message = training_queue.start()
        self.assertFalse(ok)
        self.assertIn("empty", message)

    def _running_train(self, started, release, code=0):
        def _train(payload):
            process = FakeProc(code=code, running=True)
            training_queue.note_process(process)
            started.set()
            self.assertTrue(release.wait(timeout=3))
            process.finish(code)

        return _train

    def test_different_single_gpus_run_together(self):
        started = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]
        executor = FakeExecutor()
        self._add(
            executor,
            self._running_train(started[0], release[0]),
            name="on-gpu-1",
            gpus="1",
        )
        self._add(
            executor,
            self._running_train(started[1], release[1]),
            name="on-gpu-0",
            gpus="0",
        )
        training_queue.start()
        self.assertTrue(started[0].wait(timeout=3))
        self.assertTrue(started[1].wait(timeout=3))
        self.assertEqual(
            [row[5] for row in training_queue.rows()],
            ["running", "running"],
        )
        release[0].set()
        release[1].set()
        training_queue._runner.join(timeout=3)
        self.assertEqual(
            [row[5] for row in training_queue.rows()],
            ["done", "done"],
        )

    def test_same_gpu_stays_serial(self):
        started = threading.Event()
        release = threading.Event()
        second = threading.Event()

        def _second(payload):
            second.set()
            process = FakeProc(code=0, running=False)
            training_queue.note_process(process)

        self._add(
            FakeExecutor(),
            self._running_train(started, release),
            name="first",
            gpus="1",
        )
        self._add(FakeExecutor(), _second, name="second", gpus="1")
        training_queue.start()
        self.assertTrue(started.wait(timeout=3))
        time.sleep(0.05)
        self.assertFalse(second.is_set())
        release.set()
        training_queue._runner.join(timeout=3)
        self.assertTrue(second.is_set())
        self.assertEqual(
            [row[5] for row in training_queue.rows()],
            ["done", "done"],
        )

    def test_multi_gpu_and_blank_gpu_do_not_share(self):
        started = threading.Event()
        release = threading.Event()
        later = []

        def _later(payload):
            later.append(payload["output"])
            process = FakeProc(code=0, running=False)
            training_queue.note_process(process)

        self._add(
            FakeExecutor(),
            self._running_train(started, release),
            name="single",
            gpus="1",
        )
        self._add(
            FakeExecutor(),
            _later,
            name="multi",
            gpus="0,1",
            multi=True,
        )
        self._add(FakeExecutor(), _later, name="blank", gpus="")
        training_queue.start()
        self.assertTrue(started.wait(timeout=3))
        time.sleep(0.05)
        self.assertEqual(later, [])
        release.set()
        training_queue._runner.join(timeout=3)
        self.assertEqual(later, ["multi", "blank"])

    def test_parallel_failure_does_not_start_the_next_job(self):
        started = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]
        third = threading.Event()

        def _third(payload):
            third.set()

        self._add(
            FakeExecutor(),
            self._running_train(started[0], release[0], code=1),
            name="bad",
            gpus="1",
        )
        self._add(
            FakeExecutor(),
            self._running_train(started[1], release[1]),
            name="other-gpu",
            gpus="0",
        )
        self._add(FakeExecutor(), _third, name="after", gpus="1")
        training_queue.start()
        self.assertTrue(started[0].wait(timeout=3))
        self.assertTrue(started[1].wait(timeout=3))
        release[0].set()
        release[1].set()
        training_queue._runner.join(timeout=3)
        self.assertFalse(third.is_set())
        self.assertEqual(
            [row[5] for row in training_queue.rows()],
            ["failed", "done", "queued"],
        )

    def test_direct_start_blocked_while_gate_held(self):
        self.assertTrue(training_queue.acquire_direct())
        self.assertTrue(training_queue.direct_start_blocked())
        ok, message = training_queue.start()
        self.assertFalse(ok)
        self.assertIn("already running", message)
        training_queue.release_direct()
        self.assertFalse(training_queue.direct_start_blocked())


class TestCommandExecutorGate(unittest.TestCase):
    def setUp(self):
        training_queue.reset()

    def tearDown(self):
        training_queue.reset()

    def test_execute_does_not_start_when_queue_holds_the_gate(self):
        with gr.Blocks():
            executor = ce.CommandExecutor(headless=True)
        self.assertTrue(training_queue.acquire_direct())
        try:
            with patch.object(ce.subprocess, "Popen") as popen, patch.object(ce, "log"):
                executor.execute_command(["echo", "hi"])
            popen.assert_not_called()
            self.assertIsNone(executor.process)
        finally:
            training_queue.release_direct()

    def test_direct_execute_releases_gate_when_process_exits(self):
        with gr.Blocks():
            executor = ce.CommandExecutor(headless=True)
        proc = MagicMock()
        proc.stdout = None
        proc.poll.return_value = None
        proc.returncode = None
        entered = threading.Event()
        release = threading.Event()

        def _wait():
            entered.set()
            self.assertTrue(release.wait(timeout=2))
            proc.poll.return_value = 0
            proc.returncode = 0
            return 0

        proc.wait.side_effect = _wait
        with (
            patch.object(ce.subprocess, "Popen", return_value=proc),
            patch.object(ce, "log"),
        ):
            executor.execute_command(["echo", "hi"])
        self.assertTrue(entered.wait(timeout=2))
        self.assertTrue(training_queue._gate.locked())
        release.set()
        deadline = time.time() + 2
        while training_queue._gate.locked() and time.time() < deadline:
            time.sleep(0.01)
        self.assertFalse(training_queue._gate.locked())

    def test_queue_starts_two_single_gpu_commands_on_one_executor(self):
        with gr.Blocks():
            executor = ce.CommandExecutor(headless=True)
        procs = []

        def popen(*args, **kwargs):
            proc = MagicMock()
            proc.stdout = None
            proc.poll.return_value = None
            proc.pid = len(procs) + 10
            procs.append(proc)
            return proc

        training_queue._tls.active = True
        try:
            with (
                patch.object(ce.subprocess, "Popen", side_effect=popen),
                patch.object(ce, "log"),
            ):
                executor.execute_command(
                    ["accelerate", "launch", "--gpu_ids", "1", "train.py"]
                )
                executor.execute_command(
                    ["accelerate", "launch", "--gpu_ids", "0", "train.py"]
                )
                self.assertEqual(len(procs), 2)
                self.assertTrue(executor.is_running())
                self.assertEqual(set(executor.active_gpu_ids.split(",")), {"0", "1"})
                executor.execute_command(
                    ["accelerate", "launch", "--gpu_ids", "1", "train.py"]
                )
                executor.execute_command(
                    [
                        "accelerate",
                        "launch",
                        "--multi_gpu",
                        "--gpu_ids",
                        "0",
                        "train.py",
                    ]
                )
                self.assertEqual(len(procs), 2)
            training_queue._tls.active = False
            with (
                patch.object(ce.subprocess, "Popen", side_effect=popen),
                patch.object(ce, "log"),
            ):
                executor.execute_command(
                    ["accelerate", "launch", "--gpu_ids", "0", "train.py"]
                )
            self.assertEqual(len(procs), 2)
        finally:
            training_queue._tls.active = False
            training_queue.release_direct()


class _Widget:
    def __init__(self, value=None):
        self.value = value


class TestQueueImportExport(unittest.TestCase):
    def setUp(self):
        training_queue.reset()

    def tearDown(self):
        training_queue.reset()

    def test_export_round_trip_requeues_fields(self):
        executor = FakeExecutor()
        output_name = _Widget("live-name")
        gpu_ids = _Widget("0")
        learning_rate = _Widget(0.1)
        field_map = {
            "output_name": output_name,
            "gpu_ids": gpu_ids,
            "multi_gpu": _Widget(False),
            "learning_rate": learning_rate,
        }

        def train_fn(payload):
            self.received = payload

        training_queue.register_tab("LoRA", train_fn, field_map, executor)
        training_queue.add(
            tab="LoRA",
            output_name="exported",
            gpu_ids="1",
            multi_gpu=True,
            train_fn=train_fn,
            payload={
                output_name: "exported",
                gpu_ids: "1",
                field_map["multi_gpu"]: True,
                learning_rate: 0.0001,
            },
            executor=executor,
            fields={
                "output_name": "exported",
                "gpu_ids": "1",
                "multi_gpu": True,
                "learning_rate": 0.0001,
            },
        )
        document = training_queue.export_document()
        training_queue._jobs.clear()
        message = training_queue.import_jobs(document)
        self.assertIn("Imported 1 job", message)
        self.assertEqual(len(training_queue.rows()), 1)
        row = training_queue.rows()[0]
        self.assertEqual(row[1:], ["LoRA", "exported", "1", "true", "queued"])
        job = training_queue._jobs[0]
        self.assertIs(job.train_fn, train_fn)
        self.assertIs(job.executor, executor)
        self.assertEqual(job.payload[learning_rate], 0.0001)
        self.assertEqual(job.payload[output_name], "exported")

    def test_import_fills_missing_fields_and_skips_unknown_tabs(self):
        learning_rate = _Widget(0.2)
        training_queue.register_tab(
            "LoRA",
            lambda payload: None,
            {"output_name": _Widget("x"), "learning_rate": learning_rate},
            FakeExecutor(),
        )
        message = training_queue.import_jobs(
            {
                "version": 1,
                "jobs": [
                    {
                        "tab": "LoRA",
                        "fields": {"output_name": "from-file"},
                    },
                    {"tab": "Missing", "fields": {"output_name": "nope"}},
                    "not-a-job",
                ],
            }
        )
        self.assertIn("Imported 1 job", message)
        self.assertIn("current form", message)
        self.assertIn("Missing", message)
        self.assertEqual(len(training_queue._jobs), 1)
        job = training_queue._jobs[0]
        self.assertEqual(job.output_name, "from-file")
        self.assertEqual(job.payload[learning_rate], 0.2)
        self.assertEqual(job.status, "queued")

    def test_import_rejects_a_file_that_is_not_version_1(self):
        training_queue.register_tab("LoRA", lambda payload: None, {}, FakeExecutor())
        message = training_queue.import_jobs({"version": 2, "jobs": []})
        self.assertIn("version 1", message)
        self.assertEqual(training_queue.rows(), [])

    def _register_lora_and_dreambooth(self):
        self.lora_type = _Widget("Standard")
        self.xformers = _Widget("none")
        self.network_dim = _Widget(8)
        shared = {
            "output_name": _Widget("live"),
            "gpu_ids": _Widget("0"),
            "multi_gpu": _Widget(False),
            "learning_rate": _Widget(0.1),
            "sdxl": _Widget(False),
            "train_data_dir": _Widget(""),
        }
        training_queue.register_tab(
            "LoRA",
            lambda payload: None,
            {
                **shared,
                "LoRA_type": self.lora_type,
                "network_dim": self.network_dim,
                "xformers": self.xformers,
                "optimizer": _Widget("AdamW"),
            },
            FakeExecutor(),
        )
        training_queue.register_tab(
            "DreamBooth",
            lambda payload: None,
            dict(shared),
            FakeExecutor(),
        )

    def test_saved_config_imports_onto_the_lora_tab(self):
        self._register_lora_and_dreambooth()
        message = training_queue.import_jobs(
            {
                "output_name": "Molly_SDXL_fp16_V1",
                "gpu_ids": "1",
                "multi_gpu": False,
                "learning_rate": 3e-05,
                "sdxl": True,
                "train_data_dir": "/data/molly",
                "LoRA_type": "LoCon",
                "network_dim": 32,
                "optimizer": "AdamW8bit",
                "xformers": True,
            }
        )
        self.assertIn("Imported 1 job", message)
        self.assertNotIn("Skipped", message)
        row = training_queue.rows()[0]
        self.assertEqual(
            row[1:], ["LoRA", "Molly_SDXL_fp16_V1", "1", "false", "queued"]
        )
        job = training_queue._jobs[0]
        self.assertEqual(job.fields["LoRA_type"], "LyCORIS/LoCon")
        self.assertEqual(job.fields["xformers"], "xformers")
        self.assertEqual(job.payload[self.network_dim], 32)
        self.assertEqual(job.payload[self.lora_type], "LyCORIS/LoCon")

    def test_import_several_files_and_reports_invalid_json(self):
        self._register_lora_and_dreambooth()
        message = training_queue.import_jobs(
            {
                "files": [
                    {
                        "name": "Molly.json",
                        "document": {
                            "output_name": "Molly",
                            "gpu_ids": "1",
                            "multi_gpu": False,
                            "learning_rate": 1e-4,
                            "sdxl": True,
                            "train_data_dir": "/data/molly",
                            "LoRA_type": "Standard",
                            "network_dim": 32,
                            "optimizer": "AdamW8bit",
                        },
                    },
                    {
                        "name": "Pio.json",
                        "document": {
                            "output_name": "Pio",
                            "gpu_ids": "1",
                            "multi_gpu": True,
                            "learning_rate": 1e-4,
                            "sdxl": True,
                            "train_data_dir": "/data/pio",
                            "LoRA_type": "Standard",
                            "network_dim": 16,
                            "optimizer": "AdamW8bit",
                        },
                    },
                    {"name": "notes.json", "error": "not valid JSON"},
                    {
                        "name": "old-queue.json",
                        "document": {"version": 2, "jobs": []},
                    },
                ]
            }
        )
        self.assertIn("Imported 2 job", message)
        self.assertIn("notes.json", message)
        self.assertIn("old-queue.json", message)
        self.assertEqual(
            [row[2] for row in training_queue.rows()],
            ["Molly", "Pio"],
        )
        self.assertEqual(training_queue.rows()[1][4], "true")

    def test_unrecognized_config_adds_nothing(self):
        self._register_lora_and_dreambooth()
        message = training_queue.import_jobs({"hello": "world"})
        self.assertIn("Imported 0", message)
        self.assertIn("does not match", message)
        self.assertEqual(training_queue.rows(), [])


if __name__ == "__main__":
    unittest.main()
