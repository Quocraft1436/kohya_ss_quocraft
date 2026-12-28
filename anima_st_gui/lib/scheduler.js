// Decide whether a training job starts now, waits, or is refused.
// Estimates are conservative MiB budgets for a LoRA run with cached latents.

const HEADROOM_MIB = 1024;

const WEIGHT_MIB = {
    anima: 4800,
    lumina: 5200,
    sdxl: 5400,
    moss: 8600,
    krea2: 11000,
    zimage: 10000,
};

const ACTIVATION_MIB = {
    anima: 2200,
    lumina: 2200,
    sdxl: 2600,
    moss: 2400,
    krea2: 2800,
    zimage: 2600,
};

function resolutionOf(dataset) {
    const rows = Array.isArray(dataset?.datasets) ? dataset.datasets : [];
    let max = 1024;
    for (const row of rows) {
        const res = row.resolution;
        const values = Array.isArray(res) ? res : [res];
        for (const value of values) {
            const n = Number(value);
            if (Number.isFinite(n) && n > max) max = n;
        }
    }
    const cap = Number(dataset?.general?.max_bucket_reso);
    if (Number.isFinite(cap) && cap > 0) max = Math.min(max, cap);
    return max;
}

const DUAL = {
    anima: {resolution: 1024, blocks: 14, workers: 2},
    sdxl: {resolution: 768, blocks: 0, workers: 2},
};

function capSide(value, cap) {
    const n = Number(value);
    if (!Number.isFinite(n)) return value;
    if (n <= cap) return n;
    return Math.max(64, Math.round(cap / 64) * 64);
}

function capResolution(res, cap) {
    if (Array.isArray(res)) {
        const nums = res.map(Number).filter(n => Number.isFinite(n) && n > 0);
        if (!nums.length) return res;
        const peak = Math.max(...nums);
        if (peak <= cap) return nums;
        const scale = cap / peak;
        return nums.map(n => Math.max(64, Math.round(n * scale / 64) * 64));
    }
    return capSide(res, cap);
}

function capDataset(dataset, cap) {
    const general = {...(dataset?.general || {})};
    const current = Number(general.max_bucket_reso);
    if (!Number.isFinite(current) || current > cap) general.max_bucket_reso = cap;
    const rows = Array.isArray(dataset?.datasets) ? dataset.datasets : [];
    return {
        ...dataset,
        general,
        datasets: rows.map(row => ({
            ...row,
            resolution: capResolution(row.resolution, cap),
            batch_size: 1,
        })),
    };
}

function applyDual(archId, mode, merged, dataset) {
    const profile = DUAL[mode];
    if (!profile || mode !== archId) return {merged, dataset, applied: false, note: ''};
    const next = {
        ...merged,
        training_arguments: {...(merged.training_arguments || {})},
        dataset_arguments: {...(merged.dataset_arguments || {})},
        network_arguments: {...(merged.network_arguments || {})},
    };
    const train = next.training_arguments;
    train.gradient_checkpointing = true;
    train.max_data_loader_n_workers = Math.min(
        Number(train.max_data_loader_n_workers) || profile.workers,
        profile.workers,
    );
    train.persistent_data_loader_workers = false;
    if (profile.blocks) {
        train.blocks_to_swap = Math.max(Number(train.blocks_to_swap) || 0, profile.blocks);
        train.cpu_offload_checkpointing = false;
        train.unsloth_offload_checkpointing = false;
    }
    delete next.sample_arguments;
    next.dataset_arguments.cache_latents_to_disk = true;
    next.dataset_arguments.cache_text_encoder_outputs_to_disk = true;
    if (next.network_arguments.network_module) next.network_arguments.network_train_unet_only = true;
    const capped = capDataset(dataset, profile.resolution);
    const note = profile.blocks
        ? `${mode} dual: resolution <= ${profile.resolution}, blocks_to_swap ${train.blocks_to_swap}, samples off`
        : `${mode} dual: resolution <= ${profile.resolution}, UNet only, samples off`;
    return {merged: next, dataset: capped, applied: true, note};
}

function estimateMib(archId, training, dataset) {
    const ta = training || {};
    const weight = WEIGHT_MIB[archId] ?? 7000;
    const activation = ACTIVATION_MIB[archId] ?? 2200;
    const scale = Math.min(4, Math.max(0.5, (resolutionOf(dataset) / 1024) ** 2));
    let mib = weight + activation * scale;
    const blocks = Number(ta.blocks_to_swap) || 0;
    if (blocks > 0 && archId !== 'sdxl') {
        const kept = Math.max(2, 28 - blocks) / 28;
        mib = weight * (0.35 + 0.65 * kept) + activation * scale;
    }
    if (ta.fp8_base || ta.fp8_scaled) mib *= 0.7;
    if (ta.gradient_checkpointing === false) mib *= 1.35;
    const batch = Number(ta.train_batch_size) || 1;
    if (batch > 1) mib *= batch;
    return Math.max(1500, Math.round(mib));
}

function parseGpuIds(gpuIds) {
    return String(gpuIds || '')
        .split(',')
        .map(part => part.trim())
        .filter(part => /^\d+$/.test(part));
}

function freeOf(gpus, index) {
    const gpu = (gpus || []).find(item => String(item.index) === String(index));
    return gpu ? Number(gpu.free_mib) || 0 : 0;
}

function planStart({settings, gpus, running, job}) {
    const headroom = Number(settings?.headroom_mib) || HEADROOM_MIB;
    const ids = parseGpuIds(job.gpuIds);
    const active = (running || []).filter(item => item.type !== 'generation');
    if (!settings?.parallel && active.length > 0) {
        return settings?.smart
            ? {action: 'wait', reason: 'Another job is training. Parallel mode is off.'}
            : {action: 'reject', reason: 'Parallel job mode is off. Stop the running job or turn parallel on.'};
    }
    if (!settings?.smart) {
        if (!ids.length) return {action: 'reject', reason: 'Select a GPU in Multi-GPUs.'};
        return {action: 'start', gpuIds: ids.join(',')};
    }
    const need = (Number(job.estimate) || 0) + headroom;
    if (ids.length > 1) {
        const busy = new Set();
        for (const item of active) parseGpuIds(item.gpuIds).forEach(id => busy.add(id));
        const blocked = ids.some(id => busy.has(id));
        const room = ids.every(id => freeOf(gpus, id) >= need);
        if (!blocked && room) return {action: 'start', gpuIds: ids.join(',')};
        return {action: 'wait', reason: 'Waiting until every selected GPU has room.'};
    }
    const preferred = ids[0];
    if (preferred && freeOf(gpus, preferred) >= need) {
        return {action: 'start', gpuIds: preferred};
    }
    const candidates = (gpus || [])
        .filter(gpu => freeOf(gpus, gpu.index) >= need)
        .sort((a, b) => freeOf(gpus, b.index) - freeOf(gpus, a.index));
    if (candidates.length && (settings.parallel || active.length === 0)) {
        const chosen = String(candidates[0].index);
        return {
            action: 'start',
            gpuIds: chosen,
            moved: chosen !== preferred,
        };
    }
    return {action: 'wait', reason: `Need about ${need} MiB free. Nothing fits yet.`};
}

function selectLaunchable(queue, ctx) {
    const launched = [];
    const gpus = (ctx.gpus || []).map(gpu => ({...gpu}));
    const running = (ctx.running || []).slice();
    const parallel = !!ctx.settings?.parallel;
    for (const job of queue) {
        const decision = planStart({settings: ctx.settings, gpus, running, job});
        if (decision.action !== 'start') {
            if (!parallel) break;
            continue;
        }
        launched.push({job, decision});
        if (!parallel) break;
        for (const id of parseGpuIds(decision.gpuIds)) {
            const gpu = gpus.find(item => String(item.index) === id);
            if (gpu) gpu.free_mib = Math.max(0, (Number(gpu.free_mib) || 0) - (Number(job.estimate) || 0));
        }
        running.push({gpuIds: decision.gpuIds, type: 'training'});
    }
    return launched;
}

module.exports = {
    HEADROOM_MIB,
    DUAL,
    estimateMib,
    applyDual,
    parseGpuIds,
    planStart,
    selectLaunchable,
};
