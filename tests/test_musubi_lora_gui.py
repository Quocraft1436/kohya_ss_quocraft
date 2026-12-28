"""Krea 2 and Z-Image commands call musubi-tuner, not sd-scripts."""

import os
import unittest
from unittest.mock import patch

from kohya_gui import lora_gui
from conftest import (
    build_train_model_kwargs,
    mock_executor,
    run_train_model_and_load_toml,
)

FIXTURE = "test/config/locon-AdamW8bit-toml.json"
NUMERIC_FIXUPS = (
    "max_train_steps",
    "max_train_epochs",
    "num_processes",
    "num_machines",
    "gradient_accumulation_steps",
    "seed",
    "vae_batch_size",
    "save_every_n_steps",
    "save_every_n_epochs",
    "save_last_n_steps",
    "save_last_n_steps_state",
    "save_last_n_epochs",
    "save_last_n_epochs_state",
    "lr_scheduler_num_cycles",
    "min_bucket_reso",
    "max_bucket_reso",
    "bucket_reso_steps",
    "max_data_loader_n_workers",
    "keep_tokens",
    "clip_skip",
    "max_token_length",
    "caption_dropout_every_n_epochs",
    "min_snr_gamma",
    "min_timestep",
    "max_timestep",
    "sample_every_n_steps",
    "sample_every_n_epochs",
    "gpu_ids",
    "main_process_port",
    "num_cpu_threads_per_process",
    "t5xxl_max_token_length",
    "block_lr_zero_threshold",
)
STRING_OVERRIDES = (
    "ae",
    "clip_l",
    "t5xxl",
    "sd3_clip_l",
    "sd3_t5xxl",
    "t5xxl_device",
    "t5xxl_dtype",
    "huggingface_repo_id",
    "huggingface_token",
    "huggingface_repo_type",
    "huggingface_repo_visibility",
    "huggingface_path_in_repo",
    "metadata_author",
    "metadata_description",
    "metadata_license",
    "metadata_tags",
    "metadata_title",
    "log_with",
    "log_config",
    "log_tracker_config",
    "loss_type",
    "huber_schedule",
    "lr_scheduler_type",
    "dynamo_backend",
    "dynamo_mode",
    "extra_accelerate_launch_args",
    "network_weights",
    "model_prediction_type",
    "timestep_sampling",
    "train_blocks",
    "weighting_scheme",
    "in_dims",
    "krea2_vae",
    "krea2_text_encoder",
    "krea2_timestep_sampling",
    "zimage_vae",
    "zimage_text_encoder",
    "zimage_timestep_sampling",
)


def _run(overrides):
    kwargs = build_train_model_kwargs(
        lora_gui.train_model,
        FIXTURE,
        numeric_fixups=NUMERIC_FIXUPS,
        string_overrides=STRING_OVERRIDES,
        overrides=overrides,
    )
    return run_train_model_and_load_toml(lora_gui, kwargs), kwargs


class TestKrea2LoraConfig(unittest.TestCase):
    OVERRIDES = {
        "LoRA_type": "Krea 2",
        "krea2_checkbox": True,
        "krea2_vae": "/models/qwen_image_vae.safetensors",
        "krea2_text_encoder": "/models/qwen3vl_4b.safetensors",
        "krea2_timestep_sampling": "krea2_shift",
        "krea2_discrete_flow_shift": 2.5,
        "xformers": "sdpa",
    }

    def test_config_uses_musubi_flags(self):
        config, kwargs = _run(self.OVERRIDES)
        self.assertEqual(config.get("network_module"), "networks.lora_krea2")
        self.assertEqual(config.get("dit"), kwargs["pretrained_model_name_or_path"])
        self.assertNotIn("pretrained_model_name_or_path", config)
        self.assertEqual(config.get("vae"), "/models/qwen_image_vae.safetensors")
        self.assertEqual(config.get("text_encoder"), "/models/qwen3vl_4b.safetensors")
        self.assertEqual(config.get("timestep_sampling"), "krea2_shift")
        self.assertEqual(config.get("discrete_flow_shift"), 2.5)
        self.assertEqual(config.get("weighting_scheme"), "none")
        self.assertTrue(config.get("sdpa"))

    def test_command_calls_musubi_script(self):
        with patch.object(lora_gui, "print_command_and_toml") as mocked:
            kwargs = build_train_model_kwargs(
                lora_gui.train_model,
                FIXTURE,
                numeric_fixups=NUMERIC_FIXUPS,
                string_overrides=STRING_OVERRIDES,
                overrides=self.OVERRIDES,
            )
            mock_executor(lora_gui)
            with patch.object(
                lora_gui, "get_executable_path", return_value="accelerate"
            ):
                lora_gui.train_model(**kwargs)
        run_cmd = mocked.call_args[0][0]
        script = next(
            part for part in run_cmd if part.endswith("krea2_train_network.py")
        )
        self.assertTrue(
            script.endswith(os.path.join("musubi-tuner", "krea2_train_network.py"))
        )
        self.assertFalse(any("sd-scripts" in part for part in run_cmd))


class TestZImageLoraConfig(unittest.TestCase):
    OVERRIDES = {
        "LoRA_type": "Z-Image",
        "zimage_checkbox": True,
        "zimage_vae": "/models/zimage-vae.safetensors",
        "zimage_text_encoder": "/models/qwen3.safetensors",
        "zimage_timestep_sampling": "shift",
        "zimage_discrete_flow_shift": 2.0,
        "xformers": "sdpa",
    }

    def test_config_uses_musubi_flags(self):
        config, kwargs = _run(self.OVERRIDES)
        self.assertEqual(config.get("network_module"), "networks.lora_zimage")
        self.assertEqual(config.get("dit"), kwargs["pretrained_model_name_or_path"])
        self.assertNotIn("pretrained_model_name_or_path", config)
        self.assertEqual(config.get("vae"), "/models/zimage-vae.safetensors")
        self.assertEqual(config.get("text_encoder"), "/models/qwen3.safetensors")
        self.assertEqual(config.get("timestep_sampling"), "shift")
        self.assertEqual(config.get("discrete_flow_shift"), 2.0)
        self.assertEqual(config.get("weighting_scheme"), "none")

    def test_command_calls_musubi_script(self):
        with patch.object(lora_gui, "print_command_and_toml") as mocked:
            kwargs = build_train_model_kwargs(
                lora_gui.train_model,
                FIXTURE,
                numeric_fixups=NUMERIC_FIXUPS,
                string_overrides=STRING_OVERRIDES,
                overrides=self.OVERRIDES,
            )
            mock_executor(lora_gui)
            with patch.object(
                lora_gui, "get_executable_path", return_value="accelerate"
            ):
                lora_gui.train_model(**kwargs)
        script = next(
            part
            for part in mocked.call_args[0][0]
            if part.endswith("zimage_train_network.py")
        )
        self.assertTrue(
            script.endswith(os.path.join("musubi-tuner", "zimage_train_network.py"))
        )


if __name__ == "__main__":
    unittest.main()
