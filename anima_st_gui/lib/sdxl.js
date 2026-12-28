// SDXL uses a single checkpoint and the standard Kohya LoRA network.
function configureTraining(merged, dataset) {
    const train = merged.training_arguments;
    const network = merged.network_arguments;
    const model = merged.model_arguments;
    if (!model.pretrained_model_name_or_path?.trim()) {
        throw new Error('Set the SDXL checkpoint in Global Settings → SDXL Models.');
    }
    if (!model.vae?.trim()) delete model.vae;
    if (train.use_muon) throw new Error('Muon requires Anima full finetuning.');
    for (const key of Object.keys(train)) {
        if (key.startsWith('muon_') || ['use_muon', 'freeze_inserted_only_training',
            'flash_attn', 'blocks_to_swap', 'unsloth_offload_checkpointing',
            'cpu_offload_checkpointing'].includes(key)) delete train[key];
    }

    const opts = merged.sdxl_arguments;
    opts.no_half_vae ??= true;
    opts.sdpa ??= true;
    const isLora = !!network.network_module;
    if (isLora) {
        delete opts.train_text_encoder;
    } else {
        if (opts.train_text_encoder && train.text_encoder_lr != null) {
            train.learning_rate_te1 = train.learning_rate_te2 = train.text_encoder_lr;
        }
        delete train.text_encoder_lr;
    }

    const trainsEncoder = isLora ? !network.network_train_unet_only : opts.train_text_encoder;
    const dynamicCaptions = dataset.datasets.some(d => d.subsets.some(subset => {
        const s = {...dataset.general, ...d, ...subset};
        return s.shuffle_caption || s.caption_dropout_rate > 0 || s.caption_tag_dropout_rate > 0 ||
            s.caption_dropout_every_n_epochs > 0 || s.token_warmup_step > 0;
    }));
    if (trainsEncoder || dynamicCaptions) {
        merged.dataset_arguments.cache_text_encoder_outputs_to_disk = false;
    }
}

function generationArgs(merged, prompts, output, body) {
    const model = merged.model_arguments;
    const train = merged.training_arguments;
    const isLora = !!merged.network_arguments.network_module;
    const weights = body.network_weights;
    const checkpoint = !isLora && weights ? weights : model.pretrained_model_name_or_path;
    const args = ['--ckpt', checkpoint, '--from_file', prompts, '--outdir', output,
        '--seed', String(train.seed ?? 42), '--no_preview'];
    if (model.vae) args.push('--vae', model.vae);
    if (merged.sdxl_arguments.sdpa) args.push('--sdpa');
    if (['bf16', 'fp16'].includes(train.mixed_precision)) args.push('--' + train.mixed_precision);
    if (isLora && weights) {
        args.push('--network_module', 'networks.lora', '--network_weights', weights,
            '--network_mul', String(body.network_mul ?? 1));
    }
    return args;
}

module.exports = {configureTraining, generationArgs};
