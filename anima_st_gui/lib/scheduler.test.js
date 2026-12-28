const test = require('node:test');
const assert = require('node:assert/strict');
const {estimateMib, applyDual, planStart, selectLaunchable, HEADROOM_MIB} = require('./scheduler');

const gpu16 = [{index: 0, free_mib: 14000, total_mib: 16311}];

test('1536 Anima costs more than 1024 Anima', () => {
    const wide = estimateMib('anima', {blocks_to_swap: 0, gradient_checkpointing: true}, {
        datasets: [{resolution: [1536, 1536]}],
        general: {max_bucket_reso: 1536},
    });
    const square = estimateMib('anima', {blocks_to_swap: 0, gradient_checkpointing: true}, {
        datasets: [{resolution: [1024, 1024]}],
        general: {max_bucket_reso: 1024},
    });
    assert.ok(wide > square);
});

test('block swap lowers the Anima estimate', () => {
    const dataset = {datasets: [{resolution: [1024, 1024]}], general: {max_bucket_reso: 1024}};
    const plain = estimateMib('anima', {gradient_checkpointing: true}, dataset);
    const swapped = estimateMib('anima', {blocks_to_swap: 16, gradient_checkpointing: true}, dataset);
    assert.ok(swapped < plain);
});

test('parallel off rejects a second job', () => {
    const decision = planStart({
        settings: {parallel: false, smart: false, headroom_mib: 1024},
        gpus: gpu16,
        running: [{gpuIds: '0', type: 'training'}],
        job: {gpuIds: '0', estimate: 6000},
    });
    assert.equal(decision.action, 'reject');
});

test('smart pack starts a second job on the same GPU when memory remains', () => {
    const decision = planStart({
        settings: {parallel: true, smart: true, headroom_mib: 1024},
        gpus: [{index: 0, free_mib: 8000, total_mib: 16311}],
        running: [{gpuIds: '0', type: 'training'}],
        job: {gpuIds: '0', estimate: 6000},
    });
    assert.equal(decision.action, 'start');
    assert.equal(decision.gpuIds, '0');
});

test('smart pack waits when the leftover VRAM is short', () => {
    const decision = planStart({
        settings: {parallel: true, smart: true, headroom_mib: 1024},
        gpus: [{index: 0, free_mib: 5000, total_mib: 16311}],
        running: [{gpuIds: '0', type: 'training'}],
        job: {gpuIds: '0', estimate: 6000},
    });
    assert.equal(decision.action, 'wait');
});

test('smart pack moves a job onto the GPU with room', () => {
    const decision = planStart({
        settings: {parallel: true, smart: true, headroom_mib: 1024},
        gpus: [
            {index: 0, free_mib: 2000, total_mib: 16311},
            {index: 1, free_mib: 12000, total_mib: 16311},
        ],
        running: [{gpuIds: '0', type: 'training'}],
        job: {gpuIds: '0', estimate: 6000},
    });
    assert.equal(decision.action, 'start');
    assert.equal(decision.gpuIds, '1');
    assert.equal(decision.moved, true);
});

test('parallel pack skips a job that does not fit and starts the next one', () => {
    const launched = selectLaunchable([
        {name: 'big', gpuIds: '0', estimate: 12000},
        {name: 'small', gpuIds: '0', estimate: 4000},
    ], {
        settings: {parallel: true, smart: true, headroom_mib: 1024},
        gpus: [{index: 0, free_mib: 6000, total_mib: 16311}],
        running: [],
    });
    assert.deepEqual(launched.map(item => item.job.name), ['small']);
});

test('anima dual caps resolution and swaps blocks', () => {
    const dataset = {
        general: {max_bucket_reso: 1536},
        datasets: [{resolution: [1536, 1024], batch_size: 2, subsets: []}],
    };
    const shaped = applyDual('anima', 'anima', {
        training_arguments: {blocks_to_swap: 0, max_data_loader_n_workers: 4, sample_every_n_epochs: 1},
        dataset_arguments: {},
        network_arguments: {network_module: 'networks.lora_anima'},
        sample_arguments: {sample_prompts: 'x'},
    }, dataset);
    assert.equal(shaped.applied, true);
    assert.equal(shaped.merged.training_arguments.blocks_to_swap, 14);
    assert.equal(shaped.merged.sample_arguments, undefined);
    assert.equal(shaped.merged.network_arguments.network_train_unet_only, true);
    assert.equal(shaped.dataset.general.max_bucket_reso, 1024);
    assert.ok(Math.max(...shaped.dataset.datasets[0].resolution) <= 1024);
    assert.equal(shaped.dataset.datasets[0].resolution[0], 1024);
    assert.equal(shaped.dataset.datasets[0].batch_size, 1);
});

test('sdxl dual stays under half a 16GB card and ignores Anima jobs', () => {
    const dataset = {general: {max_bucket_reso: 1024}, datasets: [{resolution: [1024, 1024], batch_size: 1}]};
    const sdxl = applyDual('sdxl', 'sdxl', {
        training_arguments: {},
        dataset_arguments: {},
        network_arguments: {network_module: 'networks.lora'},
    }, dataset);
    assert.equal(sdxl.merged.training_arguments.blocks_to_swap, undefined);
    assert.equal(sdxl.dataset.general.max_bucket_reso, 768);
    const one = estimateMib('sdxl', sdxl.merged.training_arguments, sdxl.dataset);
    assert.ok(one * 2 + HEADROOM_MIB < 16311);
    const skipped = applyDual('anima', 'sdxl', {training_arguments: {blocks_to_swap: 0}}, dataset);
    assert.equal(skipped.applied, false);
});

test('two anima dual jobs fit in 16GB', () => {
    const dataset = {general: {max_bucket_reso: 1536}, datasets: [{resolution: [1536, 1536]}]};
    const shaped = applyDual('anima', 'anima', {
        training_arguments: {gradient_checkpointing: true},
        network_arguments: {network_module: 'networks.lora_anima'},
        dataset_arguments: {},
    }, dataset);
    const one = estimateMib('anima', shaped.merged.training_arguments, shaped.dataset);
    assert.ok(one * 2 + HEADROOM_MIB < 16311);
});

test('serial smart keeps queue order', () => {
    const launched = selectLaunchable([
        {name: 'first', gpuIds: '0', estimate: 12000},
        {name: 'second', gpuIds: '0', estimate: 4000},
    ], {
        settings: {parallel: false, smart: true, headroom_mib: 1024},
        gpus: [{index: 0, free_mib: 6000, total_mib: 16311}],
        running: [],
    });
    assert.deepEqual(launched, []);
});
