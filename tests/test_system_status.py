"""Header status parsing and the queue overlay HTTP routes."""

import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from kohya_gui.class_command_executor import gpu_ids_from_command
from kohya_gui.class_queue_routes import install_kohya_routes
from kohya_gui.class_system_status import parse_gpu_status
from kohya_gui.class_training_queue import training_queue

GPU_CSV = (
    "0, GPU-aaa, NVIDIA RTX 5060 Ti, 512, 16384, 2, 40\n"
    "1, GPU-bbb, NVIDIA RTX 3060, 9216, 12288, 95, 71\n"
)
APPS_CSV = "GPU-bbb, 4242\n"


class TestGpuStatus(unittest.TestCase):
    def test_marks_training_from_process_pid_and_named_index(self):
        gpus = parse_gpu_status(
            GPU_CSV, APPS_CSV, training_pids={4242}, forced_indexes={0}
        )
        self.assertEqual([gpu["index"] for gpu in gpus], [0, 1])
        self.assertEqual(gpus[0]["state"], "TRAINING")
        self.assertEqual(gpus[0]["vram_used_gb"], 0.5)
        self.assertEqual(gpus[0]["vram_total_gb"], 16.0)
        self.assertEqual(gpus[0]["usage_percent"], 2)
        self.assertEqual(gpus[0]["temperature_c"], 40)
        self.assertEqual(gpus[1]["state"], "TRAINING")
        self.assertEqual(gpus[1]["usage_percent"], 95)
        self.assertEqual(gpus[1]["temperature_c"], 71)

    def test_idle_when_nothing_is_training(self):
        gpus = parse_gpu_status(GPU_CSV, "", training_pids=set(), forced_indexes=set())
        self.assertEqual([gpu["state"] for gpu in gpus], ["IDLE", "IDLE"])

    def test_non_numeric_sensors_become_none(self):
        csv = "0, GPU-aaa, Name, [N/A], [N/A], [N/A], [N/A]\n"
        gpus = parse_gpu_status(csv, "", training_pids=set(), forced_indexes=set())
        self.assertIsNone(gpus[0]["vram_used_gb"])
        self.assertIsNone(gpus[0]["usage_percent"])
        self.assertIsNone(gpus[0]["temperature_c"])

    def test_gpu_ids_from_command(self):
        self.assertEqual(
            gpu_ids_from_command(
                ["accelerate", "launch", "--gpu_ids", "0,1", "train.py"]
            ),
            "0,1",
        )
        self.assertEqual(gpu_ids_from_command(["train.py"]), "")


class TestQueueRoutes(unittest.TestCase):
    def setUp(self):
        training_queue.reset()
        app = FastAPI()
        install_kohya_routes(app)
        self.client = TestClient(app)

    def tearDown(self):
        training_queue.reset()

    def test_queue_and_system_routes(self):
        with patch(
            "kohya_gui.class_queue_routes.collect_system_status",
            return_value={"cpu_percent": 3.0, "ram_used_gb": 1.0, "gpus": []},
        ):
            system = self.client.get("/kohya/system")
        self.assertEqual(system.status_code, 200)
        self.assertEqual(system.json()["cpu_percent"], 3.0)

        training_queue.add(
            tab="LoRA",
            output_name="probe",
            gpu_ids="1",
            multi_gpu=False,
            train_fn=lambda payload: None,
            payload={},
            executor=None,
        )
        listed = self.client.get("/kohya/queue")
        self.assertEqual(listed.json()["rows"][0][2], "probe")
        removed = self.client.post(
            "/kohya/queue/action", json={"action": "remove", "row": 1}
        )
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(removed.json()["rows"], [])

    def test_start_on_empty_queue_reports_message(self):
        response = self.client.post("/kohya/queue/action", json={"action": "start"})
        self.assertIn("empty", response.json()["message"])

    def test_auth_blocks_anonymous_calls(self):
        app = FastAPI()
        app.auth = {"user": "secret"}
        app.auth_dependency = None
        app.cookie_id = "test"
        app.tokens = {}
        install_kohya_routes(app)
        client = TestClient(app)
        self.assertEqual(client.get("/kohya/queue").status_code, 401)


if __name__ == "__main__":
    unittest.main()
