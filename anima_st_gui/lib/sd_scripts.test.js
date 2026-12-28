const test = require('node:test');
const assert = require('node:assert/strict');
const {flattenSdScriptsConfig, prepareExternalConfig} = require('./sd_scripts');

const arch = {max_blocks_to_swap: 40, max_text_encoder_blocks_to_swap: 32};

test('flattens a nested job and drops Anima-only keys', () => {
    const flat = flattenSdScriptsConfig({
        model_arguments: {
            pretrained_model_name_or_path: '/models/moss.safetensors',
            text_encoder: '/models/qwen.safetensors',
            vae: ''
        },
        dataset_arguments: {dataset_config: '/jobs/dataset.toml', cache_latents_to_disk: true},
        training_arguments: {
            learning_rate: 1e-4,
            use_muon: true,
            muon_lr: 1e-4,
            flash_attn: true,
            use_fsdp: false,
            fsdp_offload_params: true,
            blocks_to_swap: 48,
            timestep_sampling: 'sigmoid'
        },
        network_arguments: {
            network_module: 'networks.lora_generic',
            network_dim: 16,
            auto_resume_last_state: true
        },
        moss_arguments: {
            timestep_sampling: 'truncated_logit_normal',
            discrete_flow_shift: 1,
            logit_mean: -1.09,
            logit_std: 0.95,
            text_encoder_blocks_to_swap: 40
        }
    }, arch);

    assert.equal(flat.pretrained_model_name_or_path, '/models/moss.safetensors');
    assert.equal(flat.network_module, 'networks.lora_generic');
    assert.equal(flat.timestep_sampling, 'truncated_logit_normal');
    assert.equal(flat.logit_mean, -1.09);
    assert.equal(flat.attn_mode, 'flash');
    assert.equal(flat.blocks_to_swap, 40);
    assert.equal(flat.text_encoder_blocks_to_swap, 32);
    assert.equal(flat.vae, undefined);
    for (const key of ['use_muon', 'muon_lr', 'flash_attn', 'use_fsdp', 'fsdp_offload_params', 'auto_resume_last_state', 'model_arguments']) {
        assert.equal(flat[key], undefined);
    }
});

test('musubi config renames the DiT and keeps flash_attn', () => {
    const flat = prepareExternalConfig({
        model_arguments: {pretrained_model_name_or_path: '/models/raw.safetensors', vae: '/models/vae.safetensors'},
        training_arguments: {flash_attn: true, blocks_to_swap: 40, use_muon: true, fp8_base: true},
        network_arguments: {network_module: 'networks.lora_krea2'}
    }, {script_root: 'musubi', max_blocks_to_swap: 26, keep_keys: ['flash_attn']});
    assert.equal(flat.dit, '/models/raw.safetensors');
    assert.equal(flat.pretrained_model_name_or_path, undefined);
    assert.equal(flat.flash_attn, true);
    assert.equal(flat.attn_mode, undefined);
    assert.equal(flat.weighting_scheme, 'none');
    assert.equal(flat.blocks_to_swap, 26);
    assert.equal(flat.fp8_scaled, true);
    assert.equal(flat.use_muon, undefined);
    assert.equal(flat.network_module, 'networks.lora_krea2');
});
