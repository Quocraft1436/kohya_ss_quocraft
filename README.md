# kohya_ss mod

Personal fork of [bmaltais/kohya_ss](https://github.com/bmaltais/kohya_ss) v26 (classic Gradio GUI). It keeps that GUI and adds an AnimaSTGUI training screen, a parallel GPU queue, and extra image architectures. This is not upstream GUI v2. Upstream v28 runs one job at a time and is not this queue.

License remains Apache 2.0. See [LICENSE.md](LICENSE.md).


| Anima | Classic |
| :---: | :---: |
| ![AnimaSTGUI](./demos/anima.png) | ![Kohya_ss GUI](./demos/classic.png) |
| *anima.png* | *classic.png* |

## What this mod adds

Two screens share one checkout:

| Screen | Launch | What it trains |
| --- | --- | --- |
| Classic GUI | `./gui.sh` or `./gui-uv.sh` | LoRA, DreamBooth, fine-tune, textual inversion, LECO, Anima LLLite |
| AnimaSTGUI | `./gui-uv.sh --mode AnimaSTGUI` | Job editor for Anima, Lumina, SDXL, MOSS-Image, Krea 2, and Z-Image |

The classic GUI still supports the v26 base models: SD 1.5 / 2.x, SDXL, SD3, FLUX.1, Lumina, Anima, and HunyuanImage-2.1. This mod adds three LoRA types on the LoRA tab:

- **MOSS-Image** calls `moss_image_train_network.py` in `sd-scripts` with `networks.lora_generic`.
- **Krea 2** calls `krea2_train_network.py` in [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) with `networks.lora_krea2`.
- **Z-Image** calls `zimage_train_network.py` in musubi-tuner with `networks.lora_zimage`.

The DiT path is the existing pretrained-model field. Krea 2 and Z-Image write it as `dit`. Krea 2 sampling defaults to `krea2_shift` with flow 2.5. Z-Image defaults to `shift` with flow 2.0. Both set `weighting_scheme` to `none`. Turning on `fp8_base` also writes `fp8_scaled`.

## Classic GUI queue

The queue is a floating overlay, not a Gradio tab. Add Queue sits under Start training and stores the form, including GPU IDs and the Multi GPU flag.

- One GPU id, Multi GPU off: that job may run beside a job on a different GPU id.
- A second job on the same GPU id waits until that GPU is idle.
- Multi GPU, a blank GPU id, or several ids keep the machine alone. Later jobs wait.
- A failed or cancelled job stops new launches. A job already running on another GPU is left to finish.
- The queue is in memory. It is empty after the GUI process exits.

## AnimaSTGUI

Listens on `http://127.0.0.1:7860`. Settings, jobs, and uploads stay in `anima_st_gui/.state`. That directory is gitignored. Copy it by hand when moving machines. Do not publish it.

```bash
./gui-uv.sh --mode AnimaSTGUI --inbrowser
./gui-uv.sh --mode AnimaSTGUI --jobs-dir "/mnt/training/jobs" --selection portrait
./gui-uv.sh --mode AnimaSTGUI --server_port 7860 --headless
```

`--anima-root` selects the Anima-Standalone-Trainer directory. The default is `../Anima-Standalone-Trainer`. If that folder is missing, the UI still opens. Anima, Lumina, and SDXL jobs still look there for their scripts, including `anima_gen.py`, which is not part of `sd-scripts`. A custom `--anima-root` must contain `anima_train_network.py`, `anima_train.py`, and `anima_gen.py`.

New jobs default to GPU 1. Pick a GPU that is present before starting. Global Settings → Application chooses the jobs folder. `In app` uses `anima_st_gui/.state/jobs`. An external folder is the parent of the job directories.

Architectures:

| Architecture | Scripts | Notes |
| --- | --- | --- |
| Anima, Lumina, SDXL | Anima-Standalone-Trainer root | Anima and Lumina can LoRA or full-finetune when those scripts exist. SDXL can generate samples. |
| MOSS-Image | `sd-scripts` | LoRA only in this UI. No sample button. |
| Krea 2 | `../musubi-tuner` or `MUSUBI_ROOT` | `networks.lora_krea2`. No full finetune, no sample button. |
| Z-Image | same musubi root | `networks.lora_zimage`. Needs the VAE and the text encoder. |

Empty `kohya_venv_path` uses the kohya `.venv` next to this repo for `sd-scripts` jobs. Empty `musubi_venv_path` uses `../musubi-tuner/venv`. Training uses that venv's `accelerate` when the file exists.

Closing the server stops training jobs it started.

### Sidebar scheduler

Parallel jobs are always on and have no switch. A second train can start while one is running, including on the same GPU. This matches Anima-Standalone-Trainer.

**Smart pack** is off until you turn it on. Train then waits in a queue. The server estimates VRAM, adds 1024 MiB, and starts the job when a GPU has that much free. It prefers the GPU selected on the job. If that GPU is short and another has room, the job moves. The queue retries about every 8 seconds and when a job exits. With parallel jobs on, a smaller later job can start before a larger one that does not fit. Smart pack off starts immediately on the selected GPU.

**Dual profile** rewrites only the launch files (`_merged_config.toml` and `_dual_dataset.toml`). The saved job config stays as you wrote it. Turn the profile on before starting both jobs. A job that is already running is not resized.

| Profile | Launch changes | About one job | Two jobs plus headroom |
| --- | --- | --- | --- |
| Anima dual | Long side ≤ 1024, at least 14 blocks swapped, cache latents and text encoder, UNet only, no samples | ~5440 MiB | ~11900 MiB |
| SDXL dual | Long side ≤ 768, UNet only, cache both, no samples. SDXL has no block swap | ~6860 MiB | ~14750 MiB |

Anima dual does not change an SDXL job, and SDXL dual does not change an Anima job. The budgets are estimates for a 16GB card, not a measurement of your run.

## What you need beside this repo

- Python 3.10 or 3.11 and `uv` for the classic GUI. See `gui.sh` / `gui-uv.sh`.
- Node.js 18+ for AnimaSTGUI. Dependencies are declared in `anima_st_gui/package.json`.
- `sd-scripts` as the git submodule. This branch still pins sd-scripts v0.11.1. MOSS-Image training needs a checkout that contains `moss_image_train_network.py`.
- `musubi-tuner` next to this repo, or `MUSUBI_ROOT`, for Krea 2 and Z-Image. Its own venv is separate from the kohya `.venv`.
- Anima-Standalone-Trainer next to this repo for Anima, Lumina, and SDXL jobs and for Anima sample generation.

`config.toml` in the repo root is a local classic-GUI path file. Copy `config example.toml`. It is gitignored.

## Credits

Training scripts and the original GUI are from [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) and [bmaltais/kohya_ss](https://github.com/bmaltais/kohya_ss). AnimaSTGUI trains through those scripts and through musubi-tuner. This fork does not change files inside the `sd-scripts` submodule.
