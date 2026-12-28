// sd-scripts reads one flat TOML. AnimaSTGUI jobs are nested and also carry
// trainer keys (Muon, FSDP, TP/SP) that moss_image_train_network.py does not
// accept. Flatten only when the architecture says script_root = "sd-scripts".

const DROP_EXACT = new Set([
    'use_muon', 'flash_attn', 'multigpu_mode', 'deepspeed', 'use_fsdp',
    'step_profile', 'profile_microbatch', 'freeze_inserted_only_training',
    'freeze_llm_adapter', 'auto_resume_last_state', 'use_cuda_direct',
    'no_fuse_qkv', 'sequence_parallel', 'tp_backend', 'tp_degree',
    'zero_stage', 'offload_optimizer_device', 'offload_optimizer_nvme_path',
    'offload_param_device', 'offload_param_nvme_path', 'zero3_init_flag',
    'zero3_save_16bit_model', 'fp16_master_weights_and_gradients',
    'resolution_schedule'
]);

function isDropped(key) {
    return DROP_EXACT.has(key)
        || key.startsWith('muon_')
        || key.startsWith('freeze_')
        || key.startsWith('fsdp')
        || key.startsWith('fsdp2_')
        || key.startsWith('ddp_');
}

function flattenSdScriptsConfig(merged, arch = {}) {
    const flat = {};
    for (const value of Object.values(merged)) {
        if (value && typeof value === 'object' && !Array.isArray(value)) {
            Object.assign(flat, value);
        }
    }
    const keep = new Set(arch.keep_keys || []);
    if (flat.flash_attn && !keep.has('flash_attn') && !flat.attn_mode) flat.attn_mode = 'flash';

    const out = {};
    for (const [key, value] of Object.entries(flat)) {
        if ((isDropped(key) && !keep.has(key)) || value === '' || value == null) continue;
        if (typeof value === 'object' && !Array.isArray(value)) continue;
        out[key] = value;
    }
    if (arch.max_blocks_to_swap != null && out.blocks_to_swap > arch.max_blocks_to_swap) {
        out.blocks_to_swap = arch.max_blocks_to_swap;
    }
    const teCap = arch.max_text_encoder_blocks_to_swap;
    if (teCap != null && out.text_encoder_blocks_to_swap > teCap) {
        out.text_encoder_blocks_to_swap = teCap;
    }
    return out;
}

// sd-scripts and musubi-tuner both read one flat TOML. Musubi names the DiT
// checkpoint `dit` and defaults weighting to none.
function prepareExternalConfig(merged, arch = {}) {
    const flat = flattenSdScriptsConfig(merged, arch);
    if (arch.script_root !== 'musubi') return flat;
    if (!flat.dit && flat.pretrained_model_name_or_path) {
        flat.dit = flat.pretrained_model_name_or_path;
    }
    delete flat.pretrained_model_name_or_path;
    if (!flat.weighting_scheme) flat.weighting_scheme = 'none';
    if (!flat.sdpa && !flat.flash_attn && !flat.xformers && !flat.sage_attn) flat.sdpa = true;
    if (flat.fp8_base) flat.fp8_scaled = true;
    return flat;
}

module.exports = {flattenSdScriptsConfig, prepareExternalConfig, isDropped};
