# AnimaSTGUI for Kohya

Run from the Kohya root with Node.js 18+ and a working Anima-Standalone-Trainer
installation in the adjacent directory.

```bash
./gui-uv.sh --mode AnimaSTGUI --inbrowser --prefix character_ --prefix style_
```

The server listens on http://127.0.0.1:7860. Use `--server_port` to change
the port, `--anima-root PATH` to select another installation, and
`--selection JOB_NAME` to open a saved job. Without a selection the browser
remembers the last job. Prefixes appear in New Job, Output Name and Caption Prefix.
The default Kohya mode is unchanged.

The server uses the trainer's training-ui/node_modules or a local installation
of the dependencies in this directory's package.json. Training and sampling use
the selected architecture’s scripts and venv under the selected trainer root. Check Global Settings
before training. The first launch imports the Anima and Lumina model paths and venv
setting from the trainer, if available. It keeps separate settings, jobs and
uploads under `anima_st_gui/.state`. Set `--anima-data PATH` to relocate them.
Use a dedicated data directory per instance. Do not expose this local training
server to a network. Closing the server stops its running training jobs.

New jobs default to GPU 1. Review Multi-GPUs and the
separate Samples GPU selection before launching. The editor keeps an unavailable
GPU ID when saving and requires an available selection before starting.

## Jobs folder

Open Global Settings → Application → Jobs location. Select In app to use
`anima_st_gui/.state/jobs` (or `<anima-data>/jobs`). To use another directory,
select External folder and enter the parent of your job folders. For example,
if the config is `/mnt/training/jobs/portrait/config.toml`, enter
`/mnt/training/jobs`. Save Settings creates the directory if needed, remembers
it in `global_config.toml` and reloads the editor. New jobs and clones go into
the active folder. Switching folders leaves existing files in place.

Stop active jobs and TensorBoard, unload any generation model, and save
pending edits before switching. Only open trusted training folders. Avoid
managing the same job in multiple servers.

Override the saved location for a single session with `--jobs-dir` (alias
`--app-path`). Omit the flag to edit the location in the UI again.

```bash
./gui-uv.sh --mode AnimaSTGUI --jobs-dir app
./gui-uv.sh --mode AnimaSTGUI --jobs-dir "/mnt/training/jobs" --selection portrait
```

## Training → Arch Model

Choose Anima, Lumina or SDXL. Set the matching model paths under Global Settings
before training. The Network tab selects LoRA or Full Finetune. The architecture
sets the training script, LoRA module, sampler options and generation script.

Output prefix is saved per architecture in each job's `arch_prefixes` table.
New jobs start with `anima_`, `lumina_` or `sdxl_`. Existing jobs retain their current
output name. Clear the prefix for an unprefixed output. The Output Name field
is the base name. For example, `lm_` and `portrait` produce `lm_portrait`.
The combined name appears in the preview and the merged trainer config.
Prefixes do not rename job folders or existing checkpoints. When switching
architectures, check that resume and LoRA weights match the selected model.

## SDXL

Set the checkpoint under Global Settings → SDXL Models. Leave the VAE blank
to use the checkpoint VAE. In Training → Arch Model, select SDXL. Review the
dataset resolution and bucket sizes before training. The existing dataset is
preserved when switching models. The SDXL options default to FP32 VAE and
PyTorch SDPA. Training text encoders or using dynamic captions automatically
disables caching of text encoder outputs for that run.

The installed trainer must include `sdxl_train_network.py` for LoRA,
`sdxl_train.py` for full finetuning and `sdxl_gen_img.py` for test generation.
Select one GPU for SDXL test generation. In LoRA mode the selected file is an
adapter. In full finetuning mode it replaces the base checkpoint. Generation
exits after each request. Run `node anima_st_gui/lib/sdxl.test.js` from the
Kohya root to check the argument mapping without a GPU.

## Source and changes

Adapted from the local training-ui of
[Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer)
at 7f5c336 with local modifications. See LICENSE.md for Apache 2.0.
This port adds the Kohya launcher, local binding, private storage, job selection,
prefix lists and GPU handling. It uses the installed trainer environment without running setup.
