import gradio as gr

from .common_gui import document_symbol, get_any_file_path


class mossImageTraining:
    """MOSS-Image fields for moss_image_train_network.py.

    The DiT path is the shared pretrained model box. These widgets cover the
    Qwen3.5-9B text encoder, the FLUX.2 VAE, and the options in the sd-scripts
    MOSS-Image example command.
    """

    def __init__(
        self,
        headless: bool = False,
        config: dict = {},
        moss_checkbox: gr.Checkbox = None,
    ) -> None:
        if moss_checkbox is None:
            raise ValueError("moss_checkbox must be provided")
        self.headless = headless
        self.config = config
        self.moss_checkbox = moss_checkbox

        with gr.Accordion(
            "MOSS-Image",
            open=True,
            visible=False,
            elem_classes=["moss_image_background"],
        ) as moss_accordion:
            with gr.Row():
                self.text_encoder = gr.Textbox(
                    label="Qwen3.5-9B path",
                    placeholder="First text-encoder shard or a ComfyUI ConvRot INT8 file",
                    value=self.config.get("moss_image.text_encoder", ""),
                )
                text_encoder_button = gr.Button(
                    document_symbol,
                    elem_id="open_folder_small",
                    visible=(not headless),
                )
                text_encoder_button.click(
                    get_any_file_path,
                    outputs=self.text_encoder,
                    show_progress=False,
                )
                self.vae = gr.Textbox(
                    label="FLUX.2 VAE path",
                    placeholder="flux2-vae.safetensors",
                    value=self.config.get("moss_image.vae", ""),
                )
                vae_button = gr.Button(
                    document_symbol,
                    elem_id="open_folder_small",
                    visible=(not headless),
                )
                vae_button.click(
                    get_any_file_path,
                    outputs=self.vae,
                    show_progress=False,
                )

            with gr.Row():
                self.timestep_sampling = gr.Dropdown(
                    label="Timestep sampling",
                    choices=[
                        "truncated_logit_normal",
                        "shift",
                        "sigma",
                        "uniform",
                        "sigmoid",
                        "flux_shift",
                    ],
                    value=self.config.get(
                        "moss_image.timestep_sampling", "truncated_logit_normal"
                    ),
                )
                self.discrete_flow_shift = gr.Number(
                    label="Discrete flow shift",
                    value=self.config.get("moss_image.discrete_flow_shift", 1.0),
                    step=0.1,
                )
                self.logit_mean = gr.Number(
                    label="Logit mean",
                    value=self.config.get("moss_image.logit_mean", -1.09),
                    step=0.01,
                )
                self.logit_std = gr.Number(
                    label="Logit std",
                    value=self.config.get("moss_image.logit_std", 0.95),
                    step=0.01,
                )

            with gr.Row():
                self.convrot_int8 = gr.Checkbox(
                    label="ConvRot INT8 (DiT)",
                    value=self.config.get("moss_image.convrot_int8", False),
                    info="Quantize the DiT at load. A ComfyUI *_int8_convrot file is detected without this.",
                )
                self.convrot_int8_text_encoder = gr.Checkbox(
                    label="ConvRot INT8 (text encoder)",
                    value=self.config.get(
                        "moss_image.convrot_int8_text_encoder", False
                    ),
                )
                self.max_token_length = gr.Number(
                    label="Max token length",
                    value=self.config.get("moss_image.max_token_length", 4096),
                    precision=0,
                    minimum=1,
                    maximum=4096,
                )
                self.text_encoder_blocks_to_swap = gr.Number(
                    label="Text encoder blocks to swap",
                    value=self.config.get("moss_image.text_encoder_blocks_to_swap", 0),
                    precision=0,
                    minimum=0,
                    maximum=32,
                    info="0 keeps the text encoder on the GPU. 32 is the lowest VRAM.",
                )
                self.cache_text_encoder_outputs = gr.Checkbox(
                    label="Cache text encoder outputs",
                    value=self.config.get(
                        "moss_image.cache_text_encoder_outputs", True
                    ),
                )
                self.cache_text_encoder_outputs_to_disk = gr.Checkbox(
                    label="Cache text encoder outputs to disk",
                    value=self.config.get(
                        "moss_image.cache_text_encoder_outputs_to_disk", True
                    ),
                )

        self.moss_checkbox.change(
            lambda checked: gr.Accordion(visible=checked),
            inputs=[self.moss_checkbox],
            outputs=[moss_accordion],
        )
