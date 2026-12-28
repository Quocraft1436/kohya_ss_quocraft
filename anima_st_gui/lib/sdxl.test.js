const {test} = require('node:test');
const assert = require('node:assert/strict');
const {configureTraining, generationArgs} = require('./sdxl');

function config() {
    return {
        model_arguments: {pretrained_model_name_or_path: 'base model.safetensors', vae: ''},
        training_arguments: {text_encoder_lr: 0.00005, mixed_precision: 'bf16'},
        dataset_arguments: {cache_text_encoder_outputs_to_disk: true},
        network_arguments: {network_module: 'networks.lora', network_train_unet_only: true},
        sdxl_arguments: {}
    };
}

const dataset = (subset = {}) => ({datasets: [{subsets: [subset]}]});

test('SDXL requires a base checkpoint and omits an empty optional VAE', () => {
    const job = config();
    configureTraining(job, dataset());
    assert.ok(!('vae' in job.model_arguments));
    job.model_arguments.pretrained_model_name_or_path = '';
    assert.throws(() => configureTraining(job, dataset()), /SDXL checkpoint/);
});

test('encoder caching depends on caption settings and trainable encoders', () => {
    for (const subset of [{}, {shuffle_caption: true}, {caption_dropout_rate: 0.05}]) {
        const job = config();
        configureTraining(job, dataset(subset));
        assert.equal(job.dataset_arguments.cache_text_encoder_outputs_to_disk,
            Object.keys(subset).length === 0);
    }
    const job = config();
    job.network_arguments.network_train_unet_only = false;
    configureTraining(job, dataset());
    assert.equal(job.dataset_arguments.cache_text_encoder_outputs_to_disk, false);
});

test('full finetuning sets both encoder rates and uses the selected checkpoint directly', () => {
    const job = config();
    job.network_arguments = {};
    job.sdxl_arguments.train_text_encoder = true;
    configureTraining(job, dataset());
    assert.equal(job.training_arguments.learning_rate_te1, 0.00005);
    assert.equal(job.training_arguments.learning_rate_te2, 0.00005);
    assert.equal(job.dataset_arguments.cache_text_encoder_outputs_to_disk, false);
    const args = generationArgs(job, 'prompts.txt', 'samples', {network_weights: 'full.safetensors'});
    assert.equal(args[args.indexOf('--ckpt') + 1], 'full.safetensors');
    assert.ok(!args.includes('--network_module'));
});

test('LoRA generation uses the base checkpoint, VAE, and adapter as separate arguments', () => {
    const job = config();
    job.model_arguments.vae = 'custom vae.safetensors';
    configureTraining(job, dataset());
    const args = generationArgs(job, 'prompts.txt', 'samples', {network_weights: 'adapter.safetensors'});
    assert.equal(args[args.indexOf('--ckpt') + 1], 'base model.safetensors');
    assert.equal(args[args.indexOf('--vae') + 1], 'custom vae.safetensors');
    assert.equal(args[args.indexOf('--network_module') + 1], 'networks.lora');
    assert.equal(args[args.indexOf('--network_weights') + 1], 'adapter.safetensors');
});
