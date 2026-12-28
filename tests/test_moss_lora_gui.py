"""MOSS-Image LoRA options written by the classic GUI."""

import unittest
from unittest.mock import patch

from kohya_gui import lora_gui
from conftest import (
    build_train_model_kwargs,
    run_train_model_and_load_toml,
    mock_executor,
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
    "moss_text_encoder",
    "moss_vae",
    "moss_timestep_sampling",
)

MOSS_OVERRIDES = {
    "LoRA_type": "MOSS-Image",
    "moss_checkbox": True,
    "moss_text_encoder": "/models/qwen3.5-9b.safetensors",
    "moss_vae": "/models/flux2-vae.safetensors",
    "moss_timestep_sampling": "truncated_logit_normal",
    "moss_discrete_flow_shift": 1.0,
    "moss_logit_mean": -1.09,
    "moss_logit_std": 0.95,
    "moss_convrot_int8": False,
    "moss_convrot_int8_text_encoder": True,
    "moss_max_token_length": 4096,
    "moss_text_encoder_blocks_to_swap": 0,
    "moss_cache_text_encoder_outputs": True,
    "moss_cache_text_encoder_outputs_to_disk": True,
    "fp8_base": True,
}


class TestMossLoraConfigOutput(unittest.TestCase):
    def _run_and_load_toml(self, overrides):
        kwargs = build_train_model_kwargs(
            lora_gui.train_model,
            FIXTURE,
            numeric_fixups=NUMERIC_FIXUPS,
            string_overrides=STRING_OVERRIDES,
            overrides={**MOSS_OVERRIDES, **overrides},
        )
        return run_train_model_and_load_toml(lora_gui, kwargs)

    def test_network_module_is_lora_generic(self):
        config = self._run_and_load_toml({})
        self.assertEqual(config.get("network_module"), "networks.lora_generic")

    def test_model_paths_and_sampling_are_forwarded(self):
        config = self._run_and_load_toml({})
        self.assertEqual(config.get("text_encoder"), "/models/qwen3.5-9b.safetensors")
        self.assertEqual(config.get("vae"), "/models/flux2-vae.safetensors")
        self.assertEqual(config.get("timestep_sampling"), "truncated_logit_normal")
        self.assertEqual(config.get("discrete_flow_shift"), 1.0)
        self.assertEqual(config.get("logit_mean"), -1.09)
        self.assertEqual(config.get("logit_std"), 0.95)
        self.assertEqual(config.get("moss_max_token_length"), 4096)
        self.assertTrue(config.get("convrot_int8_text_encoder"))
        self.assertNotIn("convrot_int8", config)
        self.assertNotIn("text_encoder_blocks_to_swap", config)

    def test_text_encoder_cache_and_unet_only(self):
        config = self._run_and_load_toml({})
        self.assertTrue(config.get("cache_text_encoder_outputs"))
        self.assertTrue(config.get("cache_text_encoder_outputs_to_disk"))
        self.assertTrue(config.get("network_train_unet_only"))

    def test_incompatible_sd_args_are_excluded(self):
        config = self._run_and_load_toml({})
        self.assertNotIn("max_token_length", config)
        self.assertNotIn("clip_skip", config)
        self.assertNotIn("fp8_base", config)
        self.assertNotIn("fp8_base_unet", config)

    def test_script_selection_invokes_moss_image_train_network(self):
        with patch.object(lora_gui, "print_command_and_toml") as mocked:
            kwargs = build_train_model_kwargs(
                lora_gui.train_model,
                FIXTURE,
                numeric_fixups=NUMERIC_FIXUPS,
                string_overrides=STRING_OVERRIDES,
                overrides=MOSS_OVERRIDES,
            )
            mock_executor(lora_gui)
            with patch.object(
                lora_gui, "get_executable_path", return_value="accelerate"
            ):
                lora_gui.train_model(**kwargs)
            self.assertTrue(mocked.called)
            run_cmd = mocked.call_args[0][0]
            self.assertTrue(
                any("moss_image_train_network.py" in part for part in run_cmd)
            )


if __name__ == "__main__":
    unittest.main()
