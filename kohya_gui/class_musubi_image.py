import gradio as gr

from .common_gui import document_symbol, get_any_file_path


def _path_row(label, placeholder, value, headless):
    box = gr.Textbox(label=label, placeholder=placeholder, value=value)
    button = gr.Button(
        document_symbol,
        elem_id="open_folder_small",
        visible=(not headless),
    )
    button.click(get_any_file_path, outputs=box, show_progress=False)
    return box


class krea2Training:
    """Krea 2 fields for musubi-tuner krea2_train_network.py.

    The RAW DiT path is the shared pretrained model box. Training calls
    networks.lora_krea2 beside this repo, not a script inside sd-scripts.
    """

    def __init__(self, headless=False, config=None, krea2_checkbox=None):
        if krea2_checkbox is None:
            raise ValueError("krea2_checkbox must be provided")
        config = config or {}
        self.krea2_checkbox = krea2_checkbox
        with gr.Accordion(
            "Krea 2", open=True, visible=False, elem_classes=["krea2_background"]
        ) as accordion:
            with gr.Row():
                self.vae = _path_row(
                    "Qwen-Image VAE",
                    "qwen_image_vae.safetensors",
                    config.get("krea2.vae", ""),
                    headless,
                )
                self.text_encoder = _path_row(
                    "Qwen3-VL-4B (samples only)",
                    "qwen3vl_4b_bf16.safetensors",
                    config.get("krea2.text_encoder", ""),
                    headless,
                )
            with gr.Row():
                self.timestep_sampling = gr.Dropdown(
                    label="Timestep sampling",
                    choices=["krea2_shift", "shift", "flux_shift", "sigmoid", "sigma"],
                    value=config.get("krea2.timestep_sampling", "krea2_shift"),
                )
                self.discrete_flow_shift = gr.Number(
                    label="Discrete flow shift",
                    value=config.get("krea2.discrete_flow_shift", 2.5),
                    info="Used with shift. krea2_shift follows resolution and ignores a fixed shift.",
                )
            gr.Markdown(
                "Latents and text-encoder outputs are cached by musubi-tuner "
                "`krea2_cache_latents.py` and `krea2_cache_text_encoder_outputs.py` "
                "before this run. Train the RAW DiT."
            )
        self.krea2_checkbox.change(
            lambda checked: gr.Accordion(visible=checked),
            inputs=[self.krea2_checkbox],
            outputs=[accordion],
        )


class zImageTraining:
    """Z-Image fields for musubi-tuner zimage_train_network.py."""

    def __init__(self, headless=False, config=None, zimage_checkbox=None):
        if zimage_checkbox is None:
            raise ValueError("zimage_checkbox must be provided")
        config = config or {}
        self.zimage_checkbox = zimage_checkbox
        with gr.Accordion(
            "Z-Image", open=True, visible=False, elem_classes=["zimage_background"]
        ) as accordion:
            with gr.Row():
                self.vae = _path_row(
                    "Z-Image VAE",
                    "ae.safetensors",
                    config.get("zimage.vae", ""),
                    headless,
                )
                self.text_encoder = _path_row(
                    "Qwen3 text encoder",
                    "First Qwen3 shard",
                    config.get("zimage.text_encoder", ""),
                    headless,
                )
            with gr.Row():
                self.timestep_sampling = gr.Dropdown(
                    label="Timestep sampling",
                    choices=["shift", "sigmoid", "sigma", "uniform", "flux_shift"],
                    value=config.get("zimage.timestep_sampling", "shift"),
                )
                self.discrete_flow_shift = gr.Number(
                    label="Discrete flow shift",
                    value=config.get("zimage.discrete_flow_shift", 2.0),
                )
            gr.Markdown(
                "Cache with musubi-tuner `zimage_cache_latents.py` and "
                "`zimage_cache_text_encoder_outputs.py` first. `--vae` and "
                "`--text_encoder` are required."
            )
        self.zimage_checkbox.change(
            lambda checked: gr.Accordion(visible=checked),
            inputs=[self.zimage_checkbox],
            outputs=[accordion],
        )
