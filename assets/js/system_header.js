// Fixed page header (CPU, RAM, each GPU) and a floating Training queue window.
// Both sit on document.body, outside Gradio's shadow root, so they stay put
// while the user changes tabs.
(function () {
    const POLL_MS = 2000;
    let selectedRow = null;
    let lastCount = 0;
    let dragging = null;

    function esc(value) {
        return String(value == null ? "" : value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function num(value, suffix) {
        if (value == null || value === "") return "n/a";
        return String(value) + (suffix || "");
    }

    function ensure() {
        if (document.getElementById("kohya-sysbar")) return;
        const bar = document.createElement("div");
        bar.id = "kohya-sysbar";
        bar.innerHTML =
            '<div class="kohya-chip" id="kohya-host">CPU n/a | RAM n/a</div>' +
            '<div id="kohya-gpus"></div>' +
            '<button type="button" id="kohya-queue-open">Training queue <span class="count" id="kohya-queue-count">0</span></button>';
        const win = document.createElement("div");
        win.id = "kohya-queue-window";
        win.hidden = true;
        win.innerHTML =
            '<div class="kohya-queue-panel">' +
            '<div class="kohya-queue-title" id="kohya-queue-drag">' +
            "<strong>Training queue</strong>" +
            '<button type="button" id="kohya-queue-close">Close</button>' +
            "</div>" +
            '<div class="kohya-queue-body"><table><thead><tr>' +
            "<th>#</th><th>Tab</th><th>Output name</th><th>GPU IDs</th><th>Multi GPU</th><th>Status</th>" +
            "</tr></thead><tbody id=\"kohya-queue-rows\"></tbody></table>" +
            '<div class="kohya-queue-empty" id="kohya-queue-empty">No jobs yet. Use Add queue under Start training.</div>' +
            "</div>" +
            '<div class="kohya-queue-actions">' +
            '<button type="button" class="primary" data-action="start">Train queue</button>' +
            '<button type="button" class="stop" data-action="stop">Stop queue</button>' +
            '<button type="button" data-action="remove">Remove</button>' +
            '<button type="button" data-action="up">Move up</button>' +
            '<button type="button" data-action="down">Move down</button>' +
            '<button type="button" data-action="clear">Clear finished</button>' +
            '<button type="button" data-action="export">Export</button>' +
            '<button type="button" data-action="import" title="Import a queue export or saved training configs. Several files can be selected.">Import</button>' +
            '<input type="file" id="kohya-queue-file" accept="application/json,.json" multiple hidden>' +
            "</div>" +
            '<div id="kohya-queue-msg"></div>' +
            "</div>";
        document.body.appendChild(bar);
        document.body.appendChild(win);
        document.getElementById("kohya-queue-open").addEventListener("click", function () {
            win.hidden = !win.hidden;
        });
        document.getElementById("kohya-queue-close").addEventListener("click", function () {
            win.hidden = true;
        });
        document.getElementById("kohya-queue-rows").addEventListener("click", function (event) {
            const row = event.target.closest("tr");
            if (!row) return;
            selectedRow = Number(row.getAttribute("data-row"));
            paintSelection();
        });
        win.querySelector(".kohya-queue-actions").addEventListener("click", function (event) {
            const button = event.target.closest("button");
            if (!button) return;
            const action = button.getAttribute("data-action");
            if (action === "export") {
                exportJobs();
                return;
            }
            if (action === "import") {
                document.getElementById("kohya-queue-file").click();
                return;
            }
            act(action);
        });
        document.getElementById("kohya-queue-file").addEventListener("change", function (event) {
            const files = Array.prototype.slice.call((event.target.files && event.target.files) || []);
            event.target.value = "";
            if (!files.length) return;
            Promise.all(files.map(readQueueFile)).then(function (entries) {
                fetch("/kohya/queue/import", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ files: entries }),
                })
                    .then(function (response) {
                        if (!response.ok) throw new Error("import " + response.status);
                        return response.json();
                    })
                    .then(renderQueue)
                    .catch(function () {
                        const msg = document.getElementById("kohya-queue-msg");
                        if (msg) msg.textContent = "Queue import failed.";
                    });
            });
        });
        const handle = document.getElementById("kohya-queue-drag");
        handle.addEventListener("mousedown", function (event) {
            if (event.target.closest("button")) return;
            const rect = win.getBoundingClientRect();
            dragging = {
                dx: event.clientX - rect.left,
                dy: event.clientY - rect.top,
            };
            event.preventDefault();
        });
        window.addEventListener("mousemove", function (event) {
            if (!dragging) return;
            win.style.left = Math.max(8, event.clientX - dragging.dx) + "px";
            win.style.top = Math.max(50, event.clientY - dragging.dy) + "px";
            win.style.right = "auto";
        });
        window.addEventListener("mouseup", function () {
            dragging = null;
        });
        document.addEventListener("keydown", function (event) {
            if (event.key === "Escape") win.hidden = true;
        });
    }

    function paintSelection() {
        const rows = document.querySelectorAll("#kohya-queue-rows tr");
        rows.forEach(function (row) {
            row.classList.toggle("selected", Number(row.getAttribute("data-row")) === selectedRow);
        });
    }

    function renderHost(status) {
        const host = document.getElementById("kohya-host");
        if (!host || !status) return;
        host.textContent =
            "CPU " + num(status.cpu_percent, "%") +
            " | RAM " + num(status.ram_used_gb) + "/" + num(status.ram_total_gb) + " GB";
    }

    function renderGpus(status) {
        const box = document.getElementById("kohya-gpus");
        if (!box || !status) return;
        const gpus = status.gpus || [];
        if (!gpus.length) {
            box.innerHTML = '<div class="kohya-chip">GPU n/a</div>';
            return;
        }
        box.innerHTML = gpus
            .map(function (gpu) {
                const training = gpu.state === "TRAINING";
                const title = esc(gpu.name || "");
                return (
                    '<div class="kohya-chip' + (training ? " training" : "") + '" title="' + title + '">' +
                    "GPU " + esc(gpu.index) +
                    " " + esc(gpu.state || "IDLE") +
                    " | VRAM " + num(gpu.vram_used_gb) + "/" + num(gpu.vram_total_gb) + " GB" +
                    " | " + num(gpu.usage_percent, "%") +
                    " | " + num(gpu.temperature_c, "°C") +
                    "</div>"
                );
            })
            .join("");
    }

    function renderQueue(payload) {
        const rows = (payload && payload.rows) || [];
        const body = document.getElementById("kohya-queue-rows");
        const empty = document.getElementById("kohya-queue-empty");
        const count = document.getElementById("kohya-queue-count");
        if (!body) return;
        if (count) count.textContent = String(rows.length);
        if (rows.length > lastCount) {
            document.getElementById("kohya-queue-window").hidden = false;
        }
        lastCount = rows.length;
        const known = rows.some(function (row) {
            return Number(row[0]) === selectedRow;
        });
        if (!known) selectedRow = rows.length ? Number(rows[0][0]) : null;
        body.innerHTML = rows
            .map(function (row) {
                return (
                    '<tr data-row="' + esc(row[0]) + '">' +
                    row.map(function (cell) {
                        return "<td>" + esc(cell) + "</td>";
                    }).join("") +
                    "</tr>"
                );
            })
            .join("");
        if (empty) empty.hidden = rows.length > 0;
        paintSelection();
        if (payload && payload.message) {
            const msg = document.getElementById("kohya-queue-msg");
            if (msg) msg.textContent = payload.message;
        }
    }

    function poll() {
        fetch("/kohya/system")
            .then(function (response) {
                if (!response.ok) throw new Error("system " + response.status);
                return response.json();
            })
            .then(function (status) {
                renderHost(status);
                renderGpus(status);
            })
            .catch(function () {
                const host = document.getElementById("kohya-host");
                if (host) host.textContent = "CPU n/a | RAM n/a";
            });
        fetch("/kohya/queue")
            .then(function (response) {
                if (!response.ok) throw new Error("queue " + response.status);
                return response.json();
            })
            .then(renderQueue)
            .catch(function () {});
    }

    function readQueueFile(file) {
        return new Promise(function (resolve) {
            const reader = new FileReader();
            reader.onload = function () {
                try {
                    resolve({
                        name: file.name,
                        document: JSON.parse(String(reader.result || "")),
                    });
                } catch (error) {
                    resolve({ name: file.name, error: "not valid JSON" });
                }
            };
            reader.onerror = function () {
                resolve({ name: file.name, error: "could not be read" });
            };
            reader.readAsText(file);
        });
    }

    function exportJobs() {
        fetch("/kohya/queue/export")
            .then(function (response) {
                if (!response.ok) throw new Error("export " + response.status);
                return response.blob();
            })
            .then(function (blob) {
                const url = URL.createObjectURL(blob);
                const link = document.createElement("a");
                link.href = url;
                link.download = "kohya-training-queue.json";
                document.body.appendChild(link);
                link.click();
                link.remove();
                URL.revokeObjectURL(url);
                const msg = document.getElementById("kohya-queue-msg");
                if (msg) msg.textContent = "Exported the training queue.";
            })
            .catch(function () {
                const msg = document.getElementById("kohya-queue-msg");
                if (msg) msg.textContent = "Queue export failed.";
            });
    }

    function act(action) {
        const body = { action: action };
        if (action === "remove" || action === "up" || action === "down") {
            if (selectedRow == null) {
                const msg = document.getElementById("kohya-queue-msg");
                if (msg) msg.textContent = "Select a row first.";
                return;
            }
            body.row = selectedRow;
        }
        fetch("/kohya/queue/action", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        })
            .then(function (response) {
                if (!response.ok) throw new Error("action " + response.status);
                return response.json();
            })
            .then(renderQueue)
            .catch(function () {
                const msg = document.getElementById("kohya-queue-msg");
                if (msg) msg.textContent = "Queue action failed.";
            });
    }

    window.kohyaQueueRefresh = poll;

    function boot() {
        ensure();
        poll();
        window.setInterval(poll, POLL_MS);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", boot);
    } else {
        boot();
    }
})();
