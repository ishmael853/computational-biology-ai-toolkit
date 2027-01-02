"use strict";

const TOKEN_KEY = "bioToolkitAccessToken";
let runRefreshTimer = null;

const state = {
    token: sessionStorage.getItem(TOKEN_KEY),
    user: null,
    experiments: [],
    selectedExperiment: null,
    editingExperimentId: null,
    runs: [],
};

const $ = (selector) => document.querySelector(selector);

function showLogin() {
    $("#login-view").hidden = false;
    $("#workspace-view").hidden = true;
}

function showWorkspace() {
    $("#login-view").hidden = true;
    $("#workspace-view").hidden = false;
}

function setMessage(selector, message, isError = false) {
    const element = $(selector);
    if (!element) return;
    element.textContent = message;
    element.dataset.state = isError ? "error" : "success";
    element.hidden = !message;
}

function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
    })[character]);
}

async function apiRequest(path, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("Accept", "application/json");

    const isTokenRequest = path === "/api/v1/auth/token";
    if (state.token && !isTokenRequest) {
        headers.set("Authorization", `Bearer ${state.token}`);
    }
    const isFormData = options.body instanceof FormData;
    if (options.body && !isFormData && !headers.has("Content-Type")) {
        headers.set("Content-Type", "application/json");
    }

    const response = await fetch(path, { ...options, headers });

    if (response.status === 401 && !isTokenRequest && state.token) {
        logout();
        throw new Error("Your session has expired. Please sign in again.");
    }

    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
        ? await response.json()
        : await response.text();

    if (!response.ok) {
        const detail = payload && typeof payload === "object"
            ? payload.detail
            : payload;
        throw new Error(detail || `Request failed (${response.status}).`);
    }
    return payload;
}

function stopRunRefresh() {
    if (runRefreshTimer !== null) {
        window.clearInterval(runRefreshTimer);
        runRefreshTimer = null;
    }
}

function startRunRefresh() {
    stopRunRefresh();
    runRefreshTimer = window.setInterval(() => {
        if (
            state.token &&
            state.selectedExperiment &&
            !$("#experiments-view").hidden &&
            !$("#experiment-detail").hidden
        ) {
            loadRuns();
        }
    }, 5000);
}

function setActiveView(view) {
    const canAnalyzeProteins = ["admin", "researcher"].includes(state.user?.role);
    if (["proteins", "genomes"].includes(view) && !canAnalyzeProteins) {
        view = "overview";
    }

    stopRunRefresh();
    const isOverview = view === "overview";
    const isExperiments = view === "experiments";
    $("#overview-view").hidden = !isOverview;
    $("#experiments-view").hidden = !isExperiments;
    $("#proteins-view").hidden = view !== "proteins";
    $("#genomes-view").hidden = view !== "genomes";

    state.selectedExperiment = null;
    state.editingExperimentId = null;
    $("#experiment-list").hidden = false;
    $("#experiment-detail").hidden = true;
    $("#experiment-form-panel").hidden = true;

    $("#page-title").textContent = {
        overview: "Overview",
        experiments: "Experiments",
        proteins: "Protein Analysis",
        genomes: "Genome Analysis",
    }[view];

    document.querySelectorAll("[data-view]").forEach((button) => {
        button.classList.toggle("active", button.dataset.view === view);
    });
}

function updateAccount() {
    const user = state.user;
    if (!user) return;

    $("#account-summary").textContent = user.email;
    $("#role-indicator").textContent = user.role;
    const canWrite = ["admin", "researcher"].includes(user.role);
    $("#create-experiment-button").hidden = !canWrite;
    $("#proteins-nav-link").hidden = !canWrite;
    $("#genomes-nav-link").hidden = !canWrite;
}

function renderExperiments() {
    const container = $("#experiment-list");
    const recent = $("#recent-experiments");

    if (!state.experiments.length) {
        container.innerHTML = '<p class="empty-state">No experiments found.</p>';
        recent.innerHTML = '<p class="empty-state">No recent experiments.</p>';
        return;
    }

    const rows = state.experiments.map((experiment) => `
        <tr>
            <td>${escapeHtml(experiment.name)}</td>
            <td>${escapeHtml(experiment.description || "—")}</td>
            <td>${new Date(experiment.created_at).toLocaleDateString()}</td>
            <td><button class="text-button" data-experiment-id="${escapeHtml(experiment.id)}">View</button></td>
        </tr>
    `).join("");

    container.innerHTML = `
        <div class="table-wrapper">
            <table>
                <thead><tr><th>Name</th><th>Description</th><th>Created</th><th></th></tr></thead>
                <tbody>${rows}</tbody>
            </table>
        </div>
    `;

    recent.innerHTML = state.experiments.slice(0, 5).map((experiment) => `
        <div class="recent-item">
            <strong>${escapeHtml(experiment.name)}</strong>
            <span>${new Date(experiment.created_at).toLocaleDateString()}</span>
        </div>
    `).join("");
}

async function loadExperiments() {
    const experiments = await apiRequest("/api/v1/experiments?limit=100&offset=0");
    state.experiments = experiments;
    $("#experiment-count").textContent = experiments.length;
    renderExperiments();
    await loadRunMetrics();
}

async function loadRunMetrics() {
    const results = await Promise.allSettled(
        state.experiments.map((experiment) =>
            apiRequest(`/api/v1/experiments/${encodeURIComponent(experiment.id)}/runs?limit=100&offset=0`)
        )
    );

    const runs = results
        .filter((result) => result.status === "fulfilled")
        .flatMap((result) => result.value);

    $("#run-count").textContent = runs.length;
    $("#active-count").textContent = runs.filter(
        (run) => ["pending", "running"].includes(run.status)
    ).length;
    $("#completed-count").textContent = runs.filter(
        (run) => run.status === "completed"
    ).length;
}

async function loadServiceHealth() {
    const status = $("#service-health-status");
    const button = $("#health-refresh-button");

    status.textContent = "Checking service status…";
    button.disabled = true;

    try {
        const response = await fetch("/api/v1/health", {
            headers: { Accept: "application/json" },
        });
        if (!response.ok) {
            throw new Error(`Health check failed (${response.status}).`);
        }

        const result = await response.json();
        if (result.status !== "ok") {
            throw new Error("The API service reported an unhealthy status.");
        }

        status.textContent = `Operational · ${result.service || "API service"}`;
        status.dataset.state = "success";
    } catch (error) {
        status.textContent = error.message || "API service status unavailable.";
        status.dataset.state = "error";
    } finally {
        button.disabled = false;
    }
}

async function loadWorkspace() {
    await Promise.all([
        loadExperiments().then(
            () => setMessage("#experiment-message", ""),
            (error) => setMessage("#experiment-message", error.message, true)
        ),
        loadServiceHealth(),
    ]);
}

async function authenticate() {
    const email = $("#login-form [name=email]").value.trim();
    const password = $("#login-form [name=password]").value;
    const button = $("#login-button");

    button.disabled = true;
    setMessage("#login-error", "");

    try {
        const result = await apiRequest("/api/v1/auth/token", {
            method: "POST",
            body: JSON.stringify({ email, password }),
        });

        state.token = result.access_token;
        sessionStorage.setItem(TOKEN_KEY, state.token);
        await restoreSession();
    } catch (error) {
        setMessage("#login-error", error.message, true);
    } finally {
        button.disabled = false;
    }
}

async function restoreSession() {
    if (!state.token) {
        showLogin();
        return;
    }

    try {
        state.user = await apiRequest("/api/v1/auth/me");
        updateAccount();
        showWorkspace();
        setActiveView("overview");
        await loadWorkspace();
    } catch (error) {
        if (state.token) {
            setMessage("#login-error", error.message, true);
        }
    }
}

function logout() {
    stopRunRefresh();
    state.token = null;
    state.user = null;
    state.experiments = [];
    sessionStorage.removeItem(TOKEN_KEY);
    showLogin();
}

function createExperiment() {
    if (!state.user || !["admin", "researcher"].includes(state.user.role)) {
        return;
    }

    state.editingExperimentId = null;
    $("#experiment-form").reset();
    $("#experiment-form-title").textContent = "New experiment";
    $("#save-experiment-button").textContent = "Create experiment";
    $("#experiment-form-panel").hidden = false;
    $("#experiment-list").hidden = true;
    $("#experiment-detail").hidden = true;
    $("#experiment-name").focus();
}

function closeExperimentForm() {
    const wasEditing = Boolean(state.editingExperimentId);
    state.editingExperimentId = null;
    $("#experiment-form-panel").hidden = true;

    if (wasEditing && state.selectedExperiment) {
        $("#experiment-detail").hidden = false;
        $("#experiment-list").hidden = true;
    } else {
        $("#experiment-detail").hidden = true;
        $("#experiment-list").hidden = false;
    }
}

async function saveExperiment(event) {
    event.preventDefault();

    if (!state.user || !["admin", "researcher"].includes(state.user.role)) {
        return;
    }

    const name = $("#experiment-name").value.trim();
    const description = $("#experiment-description").value.trim();
    if (!name) {
        $("#experiment-name").focus();
        return;
    }

    const editing = Boolean(state.editingExperimentId);
    const existing = state.experiments.find(
        (experiment) => experiment.id === state.editingExperimentId
    );

    const payload = {
        name,
        description: description || null,
    };

    if (editing) {
        payload.configuration = existing?.configuration ?? {};
    } else {
        payload.configuration = {};
    }

    const button = $("#save-experiment-button");
    button.disabled = true;

    try {
        await apiRequest(
            editing
                ? `/api/v1/experiments/${encodeURIComponent(state.editingExperimentId)}`
                : "/api/v1/experiments",
            {
                method: editing ? "PATCH" : "POST",
                body: JSON.stringify(payload),
            }
        );

        const editedExperimentId = state.editingExperimentId;
        state.editingExperimentId = null;
        await loadWorkspace();
        setActiveView("experiments");

        if (editing) {
            const updatedExperiment = state.experiments.find(
                (experiment) => experiment.id === editedExperimentId
            );
            if (updatedExperiment) {
                openExperiment(updatedExperiment);
            }
        }

        setMessage(
            "#experiment-message",
            editing ? "Experiment updated." : "Experiment created."
        );
    } catch (error) {
        setMessage("#experiment-message", error.message, true);
    } finally {
        button.disabled = false;
    }
}

function openExperiment(experiment) {
    state.selectedExperiment = experiment;
    state.runs = [];
    $("#scientific-results-content").innerHTML =
        '<p class="empty-state">Select a completed run to inspect its scientific results.</p>';
    $("#comparison-results-content").innerHTML =
        '<p class="empty-state">Complete at least two compatible runs to compare model performance.</p>';
    $("#export-comparison-button").hidden = true;
    $("#experiment-list").hidden = true;
    $("#experiment-detail").hidden = false;
    $("#detail-experiment-name").textContent = experiment.name;
    $("#detail-experiment-description").textContent =
        experiment.description || "No description provided.";
    $("#page-title").textContent = "Experiment details";
    startRunRefresh();
    const canWrite = ["admin", "researcher"].includes(state.user?.role);
    $("#run-form").hidden = !canWrite;
    $("#edit-experiment-button").hidden = !canWrite;
    loadRuns();
}

function renderRuns() {
    const container = $("#run-list");

    if (!state.runs.length) {
        container.innerHTML = '<p class="empty-state">No evaluation runs found.</p>';
        return;
    }

    const canCancel = ["admin", "researcher"].includes(state.user?.role);
    container.innerHTML = `
        <div class="table-wrapper">
            <table>
                <thead>
                    <tr><th>Model</th><th>Status</th><th>Attempts</th>
                    <th>Created</th><th>Duration</th><th>Action</th></tr>
                </thead>
                <tbody>
                    ${state.runs.map((run) => {
                        const cancellable = ["pending", "running"].includes(run.status);
                        const hasResults = run.status === "completed" && run.report;
                        const actions = [
                            hasResults
                                ? `<button class="text-button" data-view-run-results="${escapeHtml(run.id)}" type="button">View results</button>`
                                : "",
                            canCancel && cancellable
                                ? `<button class="text-button" data-cancel-run="${escapeHtml(run.id)}" type="button">Cancel</button>`
                                : "",
                        ].filter(Boolean).join(" ");

                        return `
                            <tr>
                                <td>${escapeHtml(run.model_name)}</td>
                                <td><span class="status status-${escapeHtml(run.status)}">${escapeHtml(run.status)}</span></td>
                                <td>${escapeHtml(run.attempt_count)} / ${escapeHtml(run.max_attempts)}</td>
                                <td>${new Date(run.created_at).toLocaleString()}</td>
                                <td>${run.duration_seconds == null ? "—" : `${Number(run.duration_seconds).toFixed(2)}s`}</td>
                                <td>${actions || "—"}</td>
                            </tr>
                        `;
                    }).join("")}
                </tbody>
            </table>
        </div>
    `;
}


function renderScientificResults(run) {
    const container = $("#scientific-results-content");
    const report = run?.report;

    if (!report || run.status !== "completed") {
        container.innerHTML = '<p class="empty-state">No completed scientific report is available.</p>';
        return;
    }

    const summary = report.summary || {};
    const execution = report.execution || {};
    const testResults = Array.isArray(report.test_results)
        ? report.test_results
        : [];
    const providerErrors = Array.isArray(execution.provider_errors)
        ? execution.provider_errors
        : [];
    const invalidResponses = testResults.filter(
        (result) => result.actual === "InvalidModelResponse"
    ).length;

    const accuracy = Number(summary.score_percentage);
    const total = Number(summary.total_tests) || 0;
    const passed = Number(summary.passed) || 0;
    const failed = Number(summary.failed) || 0;
    const missing = Number(summary.missing_responses) || 0;
    const duration = Number(execution.duration_seconds ?? run.duration_seconds);
    const usage = execution.usage_totals || {};

    const metrics = [
        ["Accuracy", Number.isFinite(accuracy) ? `${accuracy.toFixed(2)}%` : "—"],
        ["Passed cases", `${passed} / ${total}`],
        ["Failed cases", String(failed)],
        ["Missing responses", String(missing)],
        ["Invalid responses", String(invalidResponses)],
        ["Provider errors", String(providerErrors.length)],
        ["Execution duration", Number.isFinite(duration) ? `${duration.toFixed(2)}s` : "—"],
    ];

    const usageEntries = Object.entries(usage).filter(
        ([, value]) => typeof value === "number" && Number.isFinite(value)
    );

    container.innerHTML = `
        <div class="results-grid">
            ${metrics.map(([label, value]) => `
                <article class="result-card">
                    <span class="result-label">${escapeHtml(label)}</span>
                    <strong class="result-value">${escapeHtml(value)}</strong>
                </article>
            `).join("")}
        </div>
        ${total > 0 ? `
            <div class="results-note">
                <p>Case outcomes: ${passed} passed, ${failed} failed out of ${total} total.</p>
                <div class="result-bar" role="img" aria-label="${passed} of ${total} cases passed">
                    <span class="result-bar-fill" style="width: ${Math.max(0, Math.min(100, passed / total * 100))}%"></span>
                </div>
            </div>
        ` : ""}
        ${usageEntries.length ? `
            <h4>Token usage</h4>
            <ul class="usage-list">
                ${usageEntries.map(([label, value]) => `
                    <li><span>${escapeHtml(label.replaceAll("_", " "))}</span>
                    <strong>${escapeHtml(value)}</strong></li>
                `).join("")}
            </ul>
        ` : ""}
        <p class="muted results-note">
            Accuracy and case outcomes are benchmark metrics. Duration and token usage are execution metrics.
        </p>
    `;
}


function renderComparison(result) {
    const container = $("#comparison-results-content");
    const models = result.model_comparison || [];
    const persistence = result.persistence || {};

    if (models.length < 2) {
        container.innerHTML =
            '<p class="empty-state">At least two compatible completed runs are required.</p>';
        return;
    }
    $("#export-comparison-button").hidden = false;

    const modelCards = models.map((model, index) => {
        const accuracy = Math.max(
            0,
            Math.min(100, Number(model.accuracy_percentage) || 0)
        );
        const usage = Object.entries(model.usage_totals || {})
            .filter(([, value]) => typeof value === "number" && Number.isFinite(value))
            .map(([key, value]) =>
                `<span>${escapeHtml(key.replaceAll("_", " "))}: ${escapeHtml(value)}</span>`
            )
            .join("");

        return `
            <article class="comparison-model">
                <div class="comparison-model-heading">
                    <div>
                        <p class="eyebrow">RANK ${index + 1}</p>
                        <h4>${escapeHtml(model.model_name)}</h4>
                        <p class="muted">${escapeHtml(model.provider)} · ${escapeHtml(model.model_version || "Version unspecified")}</p>
                    </div>
                    <strong class="comparison-accuracy">${accuracy.toFixed(1)}%</strong>
                </div>
                <div class="result-bar" role="img" aria-label="Accuracy ${accuracy.toFixed(1)} percent">
                    <div class="result-bar-fill" style="width: ${accuracy}%"></div>
                </div>
                <div class="comparison-metrics">
                    <span>Passed: ${escapeHtml(model.passed)}</span>
                    <span>Failed: ${escapeHtml(model.failed)}</span>
                    <span>Incorrect: ${escapeHtml(model.incorrect_answers)}</span>
                    <span>Invalid: ${escapeHtml(model.invalid_responses)}</span>
                    <span>Missing: ${escapeHtml(model.missing_responses)}</span>
                    <span>Provider failures: ${escapeHtml(model.provider_failures)}</span>
                    <span>Duration: ${escapeHtml(Number(model.duration_seconds).toFixed(2))}s</span>
                    <span>Successful generations: ${escapeHtml(model.successful_generations)}</span>
                </div>
                ${usage ? `<div class="usage-list">${usage}</div>` : ""}
            </article>
        `;
    }).join("");

    const excluded = Object.entries(persistence.excluded_by_status || {})
        .map(([status, count]) => `${escapeHtml(status)}: ${escapeHtml(count)}`)
        .join(" · ");

    container.innerHTML = `
        <div class="comparison-summary">
            <p><strong>Dataset:</strong> ${escapeHtml(result.dataset?.name || "Unknown")}
                · Version ${escapeHtml(result.dataset?.version || "Unknown")}
                · ${escapeHtml(result.dataset?.total_cases ?? 0)} cases</p>
            <p><strong>Prompt version:</strong> ${escapeHtml(result.prompt_version || "Unknown")}</p>
            <p><strong>Completed runs:</strong> ${escapeHtml(persistence.completed_runs ?? models.length)}
                · <strong>Excluded:</strong> ${escapeHtml(persistence.excluded_runs ?? 0)}
                · <strong>Configurations:</strong> ${escapeHtml(persistence.distinct_model_configurations ?? models.length)}</p>
            ${excluded ? `<p class="muted">Excluded by status: ${excluded}</p>` : ""}
        </div>
        <div class="comparison-model-list">${modelCards}</div>
        <p class="results-note">${escapeHtml(result.comparison_notice || "Accuracy and operational metrics are reported separately.")}</p>
    `;
}

async function loadComparison() {
    const experiment = state.selectedExperiment;
    if (!experiment) return;

    const container = $("#comparison-results-content");
    container.innerHTML = '<p class="muted">Comparing completed runs…</p>';

    try {
        const result = await apiRequest(
            `/api/v1/experiments/${encodeURIComponent(experiment.id)}/comparison`
        );
        if (state.selectedExperiment?.id !== experiment.id) return;
        renderComparison(result);
    } catch (error) {
        if (state.selectedExperiment?.id !== experiment.id) return;
        container.innerHTML =
            `<p class="message error" role="alert">${escapeHtml(error.message || "Comparison could not be loaded.")}</p>`;
    }
}

async function exportComparisonReport() {
    const experiment = state.selectedExperiment;
    if (!experiment) return;

    const button = $("#export-comparison-button");
    button.disabled = true;

    try {
        const report = await apiRequest(
            `/api/v1/experiments/${encodeURIComponent(experiment.id)}/comparison/report`
        );

        if (state.selectedExperiment?.id !== experiment.id) return;

        const blob = new Blob(
            [JSON.stringify(report, null, 4)],
            { type: "application/json" }
        );
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");

        link.href = url;
        link.download = `comparison-${experiment.id}.json`;
        document.body.appendChild(link);
        link.click();
        link.remove();

        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
        if (state.selectedExperiment?.id !== experiment.id) return;
        setMessage(
            "#run-message",
            error.message || "Comparison report export failed.",
            true
        );
    } finally {
        button.disabled = false;
    }
}

async function loadRuns() {
    const experiment = state.selectedExperiment;
    if (!experiment) return;

    try {
        const runs = await apiRequest(
            `/api/v1/experiments/${encodeURIComponent(experiment.id)}/runs?limit=100&offset=0`
        );
        if (state.selectedExperiment?.id !== experiment.id) return;
        state.runs = runs;
        renderRuns();
        setMessage("#run-message", "");
    } catch (error) {
        setMessage("#run-message", error.message, true);
    }
}

const PROVIDER_DEFAULT_MODELS = Object.freeze({
    gemini: "gemini-3.5-flash-lite",
    ollama: "qwen2.5:1.5b",
});

function updateRunModelDefault() {
    const modelInput = $("#run-model");
    const currentModel = modelInput.value.trim();
    const knownDefaults = Object.values(PROVIDER_DEFAULT_MODELS);
    const selectedProvider = $("#run-provider").value;

    if (!currentModel || knownDefaults.includes(currentModel)) {
        modelInput.value = PROVIDER_DEFAULT_MODELS[selectedProvider] || "";
    }
}

async function submitRun(event) {
    event.preventDefault();
    const experiment = state.selectedExperiment;
    if (!experiment) return;

    const form = $("#run-form");
    const button = $("#submit-run-button");
    const data = new FormData(form);
    button.disabled = true;

    try {
        await apiRequest(
            `/api/v1/experiments/${encodeURIComponent(experiment.id)}/runs`,
            {
                method: "POST",
                body: JSON.stringify({
                    provider: String(data.get("provider")).trim(),
                    model_name: String(data.get("model_name")).trim(),
                    max_attempts: Number(data.get("max_attempts")),
                    configuration_snapshot: {},
                }),
            }
        );
        setMessage("#run-message", "Evaluation run queued successfully.");
        await loadRuns();
        await loadRunMetrics();
    } catch (error) {
        setMessage("#run-message", error.message, true);
    } finally {
        button.disabled = false;
    }
}

async function cancelRun(runId) {
    const experiment = state.selectedExperiment;
    if (!experiment) return;

    try {
        await apiRequest(
            `/api/v1/experiments/${encodeURIComponent(experiment.id)}/runs/${encodeURIComponent(runId)}/cancel`,
            { method: "POST" }
        );
        setMessage("#run-message", "Cancellation requested.");
        await loadRuns();
        await loadRunMetrics();
    } catch (error) {
        setMessage("#run-message", error.message, true);
    }
}


function renderProteinAnalysis(payload) {
    const container = $("#protein-analysis-results-content");
    const analyses = payload.analyses || {};
    const sequenceResults = analyses.sequence || [];
    const propertyResults = analyses.properties || [];
    const motifResults = analyses.motifs || [];
    const similarityResults = analyses.similarity || [];
    const errors = payload.analysis_errors || [];

    const metricCards = (items) => `
        <div class="results-grid">
            ${items.map(([label, value]) => `
                <article class="result-card">
                    <span class="result-label">${escapeHtml(label)}</span>
                    <strong class="result-value">${escapeHtml(value)}</strong>
                </article>
            `).join("")}
        </div>
    `;

    const keyValueList = (values) => {
        const entries = Array.isArray(values)
            ? values.map((item, index) => {
                if (Array.isArray(item)) {
                    return [item[0], item[1]];
                }
                if (item && typeof item === "object") {
                    return [
                        item.amino_acid ?? item.residue ?? item.key ?? index,
                        item.count ?? item.frequency ?? item.value ?? "",
                    ];
                }
                return [index, item];
            })
            : Object.entries(values || {}).map(([key, value]) => (
                Array.isArray(value) ? [value[0], value[1]] : [key, value]
            ));

        return `
            <div class="table-wrapper">
                <table>
                    <tbody>
                        ${entries.map(([key, value]) => `
                            <tr>
                                <th>${escapeHtml(key)}</th>
                                <td>${escapeHtml(value)}</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>
        `;
    };

    const compositionBars = (composition, frequencies) => {
        const frequencyMap = frequencies || {};
        const entries = Object.entries(composition || {}).filter(([, count]) => Number(count) > 0);

        return `
            <div class="protein-composition">
                ${entries.map(([residue, count]) => {
                    const frequency = Number(frequencyMap[residue] ?? 0);
                    const width = Number.isFinite(frequency)
                        ? Math.max(0, Math.min(100, frequency))
                        : 0;

                    return `
                        <div class="protein-composition-item">
                            <div class="protein-composition-label">
                                <span>${escapeHtml(residue)}</span>
                                <span>${escapeHtml(count)}</span>
                            </div>
                            <div
                                class="protein-composition-track"
                                role="img"
                                aria-label="${escapeHtml(residue)}: ${escapeHtml(frequency)} percent"
                            >
                                <span
                                    class="protein-composition-fill"
                                    style="width: ${width}%"
                                ></span>
                            </div>
                            <div class="protein-composition-value">
                                <span>Frequency</span>
                                <span>${escapeHtml(frequency)}%</span>
                            </div>
                        </div>
                    `;
                }).join("")}
            </div>
        `;
    };

    const sequenceSections = sequenceResults.map((sequence) => `
        <section class="results-note">
            <h4>${escapeHtml(sequence.sequence_id)}</h4>
            ${metricCards([
                ["Length", sequence.length],
                ["Ambiguous residues", sequence.ambiguous_count],
                ["Stop residues", sequence.stop_count],
            ])}
            <h5>Amino-acid composition and frequency</h5>
            ${compositionBars(
                sequence.amino_acid_composition,
                sequence.amino_acid_frequencies
            )}
        </section>
    `).join("");

    const propertySections = propertyResults.map((item) => `
        <section class="results-note">
            <h4>${escapeHtml(item.sequence_id)}</h4>
            ${metricCards([
                ["Molecular weight (Da)", item.molecular_weight_da],
                ["Theoretical pI", item.theoretical_pi],
                ["GRAVY", item.gravy],
                ["Aromaticity", item.aromaticity],
                ["Instability index", item.instability_index],
                ["Extinction coefficient (reduced)", item.molar_extinction_coefficient_reduced],
                ["Extinction coefficient (oxidized)", item.molar_extinction_coefficient_oxidized],
            ])}
        </section>
    `).join("");

    const motifSections = motifResults.map((item) => `
        <section class="results-note">
            <h4>${escapeHtml(item.sequence_id)}</h4>
            ${metricCards([["Total motif matches", item.total_matches]])}
            <h5>Motif counts</h5>
            ${keyValueList(item.motif_counts)}
            <h5>Match locations</h5>
            ${item.matches.length ? `
                <div class="table-wrapper">
                    <table>
                        <thead>
                            <tr><th>Motif</th><th>Start</th><th>End</th><th>Matched sequence</th></tr>
                        </thead>
                        <tbody>
                            ${item.matches.map((match) => `
                                <tr>
                                    <td>${escapeHtml(match.motif)}</td>
                                    <td>${escapeHtml(match.start)}</td>
                                    <td>${escapeHtml(match.end)}</td>
                                    <td>${escapeHtml(match.matched_sequence)}</td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>
            ` : '<p class="empty-state">No motif matches found.</p>'}
        </section>
    `).join("");

    const similaritySections = similarityResults.map((item) => `
        <section class="results-note">
            <h4>${escapeHtml(item.sequence_id_1)} vs ${escapeHtml(item.sequence_id_2)}</h4>
            ${metricCards([
                ["Alignment mode", item.mode],
                ["Alignment score", item.alignment_score],
                ["Alignment length", item.alignment_length],
                ["Percentage identity", `${item.percentage_identity}%`],
                ["Identical positions", item.identical_positions],
                ["Mismatches", item.mismatch_count],
                ["Gap residues", item.gap_residue_count],
                ["Gap openings", item.gap_opening_count],
            ])}
            <h5>Aligned sequences</h5>
            <pre>${escapeHtml(item.aligned_sequence_1)}
${escapeHtml(item.aligned_sequence_2)}</pre>
        </section>
    `).join("");

    const domainResults = analyses.domains || [];
    const domainSections = domainResults.map((item) => `
        <section class="results-note">
            <h4>${escapeHtml(item.sequence_id)}</h4>
            ${metricCards([
                ["Protein length", item.protein_length],
                ["Domain count", item.domain_count],
            ])}
            ${item.domains.length ? `
                <div class="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Domain</th><th>Accession</th><th>Start</th>
                                <th>End</th><th>E-value</th>
                                <th>Sequence coverage</th><th>Domain coverage</th>
                                <th>Overlaps</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${item.domains.map((domain) => `
                                <tr>
                                    <td>${escapeHtml(domain.domain_id)}</td>
                                    <td>${escapeHtml(domain.domain_accession)}</td>
                                    <td>${escapeHtml(domain.start)}</td>
                                    <td>${escapeHtml(domain.end)}</td>
                                    <td>${escapeHtml(domain.evalue)}</td>
                                    <td>${escapeHtml(domain.sequence_coverage)}</td>
                                    <td>${escapeHtml(domain.domain_coverage)}</td>
                                    <td>${escapeHtml(domain.overlaps)}</td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>
            ` : '<p class="empty-state">No qualifying domains found.</p>'}
        </section>
    `).join("");

    const secondaryResults = analyses.secondary_structure || [];
    const secondarySections = secondaryResults.map((item) => {
        const helix = Math.max(0, Math.min(100, Number(item.helix_percentage) || 0));
        const sheet = Math.max(0, Math.min(100, Number(item.sheet_percentage) || 0));
        const coil = Math.max(0, Math.min(100, Number(item.coil_percentage) || 0));

        return `
            <section class="protein-sequence-card">
                <h4>${escapeHtml(item.sequence_id)}</h4>
                ${metricCards([
                    ["Helix", `${item.helix_count} (${item.helix_percentage}%)`],
                    ["Sheet", `${item.sheet_count} (${item.sheet_percentage}%)`],
                    ["Coil", `${item.coil_count} (${item.coil_percentage}%)`],
                ])}
                <h5>Secondary-structure distribution</h5>
                <div
                    class="protein-structure-track"
                    role="img"
                    aria-label="Helix ${escapeHtml(item.helix_percentage)} percent, sheet ${escapeHtml(item.sheet_percentage)} percent, coil ${escapeHtml(item.coil_percentage)} percent"
                >
                    <span class="protein-structure-helix" style="width: ${helix}%"></span>
                    <span class="protein-structure-sheet" style="width: ${sheet}%"></span>
                    <span class="protein-structure-coil" style="width: ${coil}%"></span>
                </div>
                <div class="protein-structure-legend">
                    <span><i class="protein-structure-helix"></i>Helix</span>
                    <span><i class="protein-structure-sheet"></i>Sheet</span>
                    <span><i class="protein-structure-coil"></i>Coil</span>
                </div>
                <details>
                    <summary>View residue assignments (${item.residues.length})</summary>
                    <div class="table-wrapper">
                        <table>
                            <thead>
                                <tr><th>Position</th><th>Amino acid</th><th>Assignment</th><th>Structure</th></tr>
                            </thead>
                            <tbody>
                                ${item.residues.map((residue) => `
                                    <tr>
                                        <td>${escapeHtml(residue.position)}</td>
                                        <td>${escapeHtml(residue.amino_acid)}</td>
                                        <td>${escapeHtml(residue.assignment)}</td>
                                        <td>${escapeHtml(residue.structure)}</td>
                                    </tr>
                                `).join("")}
                            </tbody>
                        </table>
                    </div>
                </details>
            </section>
        `;
    }).join("");

    const errorSection = errors.length ? `
        <section class="results-note">
            <h4>Optional analysis warnings</h4>
            <ul>
                ${errors.map((item) => `
                    <li>${escapeHtml(item.sequence_id)} — ${escapeHtml(item.analysis)}:
                    ${escapeHtml(item.error)}</li>
                `).join("")}
            </ul>
        </section>
    ` : "";

    const totalResidues = sequenceResults.reduce(
        (total, item) => total + (Number(item.length) || 0),
        0
    );
    const totalMotifMatches = motifResults.reduce(
        (total, item) => total + (Number(item.total_matches) || 0),
        0
    );
    const totalDomainHits = domainResults.reduce(
        (total, item) => total + (Number(item.domain_count) || 0),
        0
    );
    const overview = `
        <section class="protein-results-overview">
            <h4>Analysis overview</h4>
            <p>${escapeHtml(payload.filename)} ·
                ${escapeHtml(payload.record_count)} sequences analyzed</p>
            ${metricCards([
                ["Sequences", sequenceResults.length],
                ["Total residues", totalResidues],
                ["Motif matches", totalMotifMatches],
                ["Domain hits", totalDomainHits],
            ])}
        </section>
    `;

    container.innerHTML = `
        ${overview}
        <p class="muted">
            File: ${escapeHtml(payload.filename)} ·
            Sequences analyzed: ${escapeHtml(payload.record_count)}
        </p>
        <h4>Sequence analysis</h4>
        ${sequenceSections || '<p class="empty-state">No sequence results.</p>'}
        ${propertyResults.length ? `<h4>Physicochemical properties</h4>${propertySections}` : ""}
        ${motifResults.length ? `<h4>Motif analysis</h4>${motifSections}` : ""}
        ${similarityResults.length ? `<h4>Pairwise similarity</h4>${similaritySections}` : ""}
        ${domainResults.length ? `<h4>Domain annotation</h4>${domainSections}` : ""}
        ${secondaryResults.length ? `<h4>Secondary structure</h4>${secondarySections}` : ""}
        ${errorSection}
    `;

    $("#protein-analysis-results").hidden = false;
}

function renderGcWindowChart(windows) {
    const validWindows = windows.filter((window) =>
        window.GC_content !== null
        && window.GC_content !== undefined
        && Number.isFinite(Number(window.GC_content))
        && Number(window.GC_content) >= 0
        && Number(window.GC_content) <= 100
        && window.start !== null
        && window.start !== undefined
        && Number.isFinite(Number(window.start))
        && Number(window.start) >= 1
        && window.end !== null
        && window.end !== undefined
        && Number.isFinite(Number(window.end))
        && Number(window.end) >= Number(window.start)
    );

    if (!validWindows.length) {
        return '<p class="muted">No valid GC-window values are available to plot.</p>';
    }

    const width = 720;
    const height = 240;
    const left = 54;
    const right = 18;
    const top = 20;
    const bottom = 42;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;

    const points = validWindows.map((window, index) => {
        const x = left + (
            validWindows.length === 1
                ? plotWidth / 2
                : index / (validWindows.length - 1) * plotWidth
        );
        const gc = Math.max(0, Math.min(100, Number(window.GC_content)));
        const y = top + (100 - gc) / 100 * plotHeight;

        return { x, y, gc, start: window.start, end: window.end };
    });

    const polyline = points.map((point) =>
        `${point.x},${point.y}`
    ).join(" ");

    const gridLines = [0, 25, 50, 75, 100].map((value) => {
        const y = top + (100 - value) / 100 * plotHeight;
        return `
            <line x1="${left}" y1="${y}" x2="${width - right}"
                y2="${y}" class="genome-chart-gridline" />
            <text x="${left - 10}" y="${y + 4}"
                text-anchor="end" class="genome-chart-label">${value}%</text>
        `;
    }).join("");

    const markers = points.map((point) => `
        <circle cx="${point.x}" cy="${point.y}" r="4"
            class="genome-chart-point">
            <title>Positions ${escapeHtml(point.start)}–${escapeHtml(point.end)}: ${point.gc.toFixed(2)}% GC</title>
        </circle>
    `).join("");

    const firstPosition = escapeHtml(validWindows[0].start);
    const lastPosition = escapeHtml(validWindows[validWindows.length - 1].end);

    return `
        <div class="genome-chart-wrapper">
            <svg class="genome-gc-chart" viewBox="0 0 ${width} ${height}"
                role="img" aria-label="Sliding-window GC content across sequence positions">
                ${gridLines}
                <line x1="${left}" y1="${top + plotHeight}"
                    x2="${width - right}" y2="${top + plotHeight}"
                    class="genome-chart-axis" />
                <polyline points="${polyline}"
                    class="genome-chart-line" />
                ${markers}
                <text x="${left}" y="${height - 12}"
                    class="genome-chart-label">${firstPosition}</text>
                <text x="${width - right}" y="${height - 12}"
                    text-anchor="end" class="genome-chart-label">${lastPosition}</text>
                <text x="${width / 2}" y="${height - 12}"
                    text-anchor="middle" class="genome-chart-axis-title">Sequence position (bases)</text>
            </svg>
        </div>
    `;
}
function renderGenomeComposition(sequence) {
    const formatPercent = (value) =>
        Number.isFinite(Number(value))
            ? `${Number(value).toFixed(2)}%`
            : "N/A";

    const renderBar = (label, value, className) => {
        const numericValue = Number(value);
        const valid = value !== null
            && value !== undefined
            && Number.isFinite(numericValue)
            && numericValue >= 0
            && numericValue <= 100;

        const percentage = valid
            ? Math.min(100, Math.max(0, numericValue))
            : 0;

        return `
            <div class="genome-composition-row">
                <div class="genome-composition-heading">
                    <span>${escapeHtml(label)}</span>
                    <strong>${valid ? formatPercent(numericValue) : "N/A"}</strong>
                </div>
                <div class="genome-composition-track"
                    role="meter"
                    aria-label="${escapeHtml(label)}"
                    aria-valuemin="0"
                    aria-valuemax="100"
                    aria-valuenow="${valid ? percentage : 0}">
                    <span class="genome-composition-fill ${className}"
                        style="width: ${percentage}%"></span>
                </div>
            </div>
        `;
    };

    const frequencies = sequence.nucleotide_frequencies || {};

    return `
        <div class="genome-composition-grid">
            <section class="genome-composition-panel">
                <h5>Base composition</h5>
                ${renderBar("GC content", sequence.GC_content, "gc")}
                ${renderBar("AT content", sequence.AT_content, "at")}
            </section>
            <section class="genome-composition-panel">
                <h5>Nucleotide frequencies</h5>
                ${["A", "T", "G", "C"].map((base) =>
                    renderBar(base, frequencies[base], `base-${base.toLowerCase()}`)
                ).join("")}
            </section>
        </div>
    `;
}
function renderGenomeComparison(comparison) {
    const records = Array.isArray(comparison?.sequences)
        ? comparison.sequences
        : [];

    if (!records.length) {
        return '<p class="empty-state">No comparative genome data available.</p>';
    }

    const format = (value, suffix = "") =>
        typeof value === "number" && Number.isFinite(value)
            ? `${value}${suffix}`
            : "N/A";

    const gcRecords = records.filter((record) =>
        typeof record.GC_content === "number" &&
        Number.isFinite(record.GC_content) &&
        record.GC_content >= 0 &&
        record.GC_content <= 100 &&
        typeof record.sequence_id === "string"
    );

    const summary = comparison.GC_content || {};
    const lengthRange = comparison.length_range || {};

    const bars = gcRecords.map((record) => `
        <div class="genome-comparison-bar-row">
            <span class="genome-comparison-bar-label">${escapeHtml(record.sequence_id)}</span>
            <div class="genome-comparison-bar-track">
                <div class="genome-comparison-bar" style="width: ${record.GC_content}%"></div>
            </div>
            <strong>${format(record.GC_content, "%")}</strong>
        </div>
    `).join("");

    const rows = records.map((record) => `
        <tr>
            <th scope="row">${escapeHtml(record.sequence_id)}</th>
            <td>${format(record.length)}</td>
            <td>${format(record.GC_content, "%")}</td>
            <td>${format(record.GC_content_delta, "%")}</td>
            <td>${format(record.GC_skew)}</td>
            <td>${format(record.AT_skew)}</td>
        </tr>
    `).join("");

    return `
        <section class="genome-comparison">
            <h3>Comparative genome analysis</h3>
            <div class="results-grid">
                <article class="result-card">
                    <span class="result-label">Genomes compared</span>
                    <strong class="result-value">${escapeHtml(format(comparison.sequence_count))}</strong>
                </article>
                <article class="result-card">
                    <span class="result-label">Total sequence length</span>
                    <strong class="result-value">${escapeHtml(format(comparison.total_length, " bases"))}</strong>
                </article>
                <article class="result-card">
                    <span class="result-label">Mean genome length</span>
                    <strong class="result-value">${escapeHtml(format(lengthRange.mean, " bases"))}</strong>
                </article>
                <article class="result-card">
                    <span class="result-label">Mean GC content</span>
                    <strong class="result-value">${escapeHtml(format(summary.mean, "%"))}</strong>
                </article>
                <article class="result-card">
                    <span class="result-label">GC-content range</span>
                    <strong class="result-value">${escapeHtml(format(summary.minimum, "%"))} – ${escapeHtml(format(summary.maximum, "%"))}</strong>
                </article>
            </div>
            <h4>GC-content comparison</h4>
            ${bars || '<p class="empty-state">No valid GC-content values to chart.</p>'}
            <h4>Comparative metrics</h4>
            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Sequence</th>
                            <th>Length</th>
                            <th>GC content</th>
                            <th>GC delta</th>
                            <th>GC skew</th>
                            <th>AT skew</th>
                        </tr>
                    </thead>
                    <tbody>${rows}</tbody>
                </table>
            </div>
        </section>
    `;
}

function renderGenomeAlignments(alignments) {
    const pairs = Array.isArray(alignments?.pairs)
        ? alignments.pairs
        : [];

    if (!pairs.length) {
        return '<section class="genome-alignments"><h3>Pairwise sequence alignment</h3><p class="empty-state">No pairwise alignments available.</p></section>';
    }

    const formatPositions = (positions) =>
        Array.isArray(positions) && positions.length
            ? escapeHtml(positions.join(", "))
            : "None";

    const formatNumber = (value) =>
        typeof value === "number" && Number.isFinite(value)
            ? escapeHtml(value)
            : "N/A";

    const rows = pairs.map((pair) => {
        const firstId = escapeHtml(pair.sequence1_id || "Unknown");
        const secondId = escapeHtml(pair.sequence2_id || "Unknown");
        const identity = formatNumber(pair.percent_identity);
        const conserved = formatNumber(pair.conserved_position_count);
        const variable = formatNumber(pair.variable_position_count);
        const gaps = formatNumber(pair.gap_position_count);
        const alignedFirst = escapeHtml(pair.aligned_sequence1 || "");
        const alignedSecond = escapeHtml(pair.aligned_sequence2 || "");

        return `
            <article class="genome-alignment-pair">
                <h5>${firstId} vs ${secondId}</h5>
                <div class="results-grid">
                    <article class="result-card">
                        <span class="result-label">Sequence identity</span>
                        <strong class="result-value">${identity}%</strong>
                    </article>
                    <article class="result-card">
                        <span class="result-label">Conserved columns</span>
                        <strong class="result-value">${conserved}</strong>
                    </article>
                    <article class="result-card">
                        <span class="result-label">Variable columns</span>
                        <strong class="result-value">${variable}</strong>
                    </article>
                    <article class="result-card">
                        <span class="result-label">Gap-containing columns</span>
                        <strong class="result-value">${gaps}</strong>
                    </article>
                </div>
                <div class="genome-alignment-sequences">
                    <p><strong>${firstId}</strong></p>
                    <code>${alignedFirst || "N/A"}</code>
                    <p><strong>${secondId}</strong></p>
                    <code>${alignedSecond || "N/A"}</code>
                </div>
                <details>
                    <summary>Conserved and variable alignment-column positions</summary>
                    <p><strong>Conserved:</strong> ${formatPositions(pair.conserved_positions)}</p>
                    <p><strong>Variable:</strong> ${formatPositions(pair.variable_positions)}</p>
                    <p><strong>Gap-containing:</strong> ${formatPositions(pair.gap_positions)}</p>
                    <p class="muted">Positions are 1-based alignment-column coordinates. Gap-containing columns are reported separately.</p>
                </details>
            </article>
        `;
    }).join("");

    return `
        <section class="genome-alignments">
            <h3>Pairwise sequence alignment</h3>
            <p class="muted">
                ${escapeHtml(alignments.mode || "global")} alignment ·
                ${formatNumber(alignments.pair_count)} sequence pairs
            </p>
            ${rows}
        </section>
    `;
}

function renderGenomeAnalysis(payload) {
    const container = $("#genome-analysis-results-content");
    const analyses = payload.analyses || {};
    const sequences = analyses.sequence || [];

    const formatValue = (value, suffix = "") => {
        if (value === null || value === undefined) return "N/A";
        return `${value}${suffix}`;
    };

    const comparisonSection = analyses.comparison
        ? renderGenomeComparison(analyses.comparison)
        : "";
    const alignmentSection = analyses.alignments
        ? renderGenomeAlignments(analyses.alignments)
        : "";

    const sections = sequences.map((sequence) => {
        const metrics = [
            ["Sequence length", sequence.length, " bases"],
            ["GC skew", formatValue(sequence.GC_skew)],
            ["AT skew", formatValue(sequence.AT_skew)],
            ["Ambiguous bases", sequence.ambiguous_count],
        ];

        const composition = renderGenomeComposition(sequence);

        const frequencies = Object.entries(
            sequence.nucleotide_frequencies || {}
        ).map(([base, frequency]) => `
            <tr>
                <th>${escapeHtml(base)}</th>
                <td>${escapeHtml(frequency)}%</td>
            </tr>
        `).join("");

        const windows = sequence.gc_windows || [];
        const windowChart = windows.length
            ? renderGcWindowChart(windows)
            : "";
        const windowSection = windows.length ? `
            <h5>Sliding-window GC content</h5>
            ${windowChart}
            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr><th>Start</th><th>End</th><th>Length</th><th>GC content</th></tr>
                    </thead>
                    <tbody>
                        ${windows.map((window) => `
                            <tr>
                                <td>${escapeHtml(window.start)}</td>
                                <td>${escapeHtml(window.end)}</td>
                                <td>${escapeHtml(window.length)}</td>
                                <td>${escapeHtml(window.GC_content)}%</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>
        ` : "";

        return `
            <section class="protein-sequence-card genome-sequence-card">
                <h4>${escapeHtml(sequence.sequence_id)}</h4>
                ${composition}
                <div class="results-grid">
                    ${metrics.map(([label, value, suffix = ""]) => `
                        <article class="result-card">
                            <span class="result-label">${escapeHtml(label)}</span>
                            <strong class="result-value">${escapeHtml(
                                typeof value === "string" ? value : formatValue(value, suffix)
                            )}</strong>
                        </article>
                    `).join("")}
                </div>
                <h5>Expected nucleotide frequencies</h5>
                <div class="table-wrapper">
                    <table><tbody>${frequencies}</tbody></table>
                </div>
                ${windowSection}
            </section>
        `;
    }).join("");

    container.innerHTML = `
        <p class="muted">${escapeHtml(payload.filename || "FASTA upload")} · ${escapeHtml(payload.record_count)} sequences analyzed</p>
        ${comparisonSection}
        ${alignmentSection}
        ${sections || '<p class="empty-state">No genome results returned.</p>'}
    `;

    $("#genome-analysis-results").hidden = false;
}

async function submitGenomeAnalysis(event) {
    event.preventDefault();

    const file = $("#genome-fasta-file").files[0];
    const button = $("#genome-analyze-button");
    const errorElement = $("#genome-analysis-error");
    const includeWindows = $("#genome-include-windows").checked;

    errorElement.textContent = "";
    errorElement.hidden = true;

    if (!file) {
        errorElement.textContent = "Select a FASTA file before submitting.";
        errorElement.hidden = false;
        return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("include_windows", String(includeWindows));
    const includeAlignments = $("#genome-include-alignments").checked;
    formData.append("include_alignments", String(includeAlignments));
    formData.append("alignment_mode", $("#genome-alignment-mode").value);

    if (includeWindows) {
        const windowSize = $("#genome-window-size").value.trim();
        const stepSize = $("#genome-step-size").value.trim();

        if (!windowSize || !Number.isInteger(Number(windowSize)) || Number(windowSize) <= 0) {
            errorElement.textContent = "Enter a positive integer window size.";
            errorElement.hidden = false;
            return;
        }

        if (stepSize && (!Number.isInteger(Number(stepSize)) || Number(stepSize) <= 0)) {
            errorElement.textContent = "Step size must be a positive integer.";
            errorElement.hidden = false;
            return;
        }

        formData.append("window_size", windowSize);
        if (stepSize) {
            formData.append("step_size", stepSize);
        }
    }

    button.disabled = true;
    button.textContent = "Analyzing...";
    $("#genome-analysis-results").hidden = true;

    try {
        const result = await apiRequest("/api/v1/genomes/analyze", {
            method: "POST",
            body: formData,
        });
        renderGenomeAnalysis(result);
    } catch (error) {
        errorElement.textContent = error.message || "Genome analysis failed.";
        errorElement.hidden = false;
    } finally {
        button.disabled = false;
        button.textContent = "Analyze genomes";
    }
}
async function submitProteinAnalysis(event) {
    event.preventDefault();

    const fileInput = $("#protein-fasta-file");
    const file = fileInput.files[0];
    const button = $("#protein-analyze-button");
    const errorElement = $("#protein-analysis-error");

    errorElement.textContent = "";
    errorElement.hidden = true;

    if (!file) {
        errorElement.textContent = "Select a FASTA file before submitting.";
        errorElement.hidden = false;
        return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append(
        "include_properties",
        String($("#protein-include-properties").checked)
    );
    formData.append(
        "include_similarity",
        String($("#protein-include-similarity").checked)
    );
    formData.append("alignment_mode", $("#protein-alignment-mode").value);
    formData.append("motifs", $("#protein-motifs").value.trim());
    const domainFile = $("#protein-domain-file").files[0];
    if (domainFile) {
        formData.append("domain_file", domainFile);
    }

    const secondaryAssignments = $("#protein-secondary-structure").value.trim();
    if (secondaryAssignments) {
        formData.append("secondary_structure_assignments", secondaryAssignments);
    }

    button.disabled = true;
    button.textContent = "Analyzing...";
    $("#protein-analysis-results").hidden = true;

    try {
        const result = await apiRequest("/api/v1/proteins/analyze", {
            method: "POST",
            body: formData,
        });
        renderProteinAnalysis(result);
    } catch (error) {
        errorElement.textContent = error.message || "Protein analysis failed.";
        errorElement.hidden = false;
    } finally {
        button.disabled = false;
        button.textContent = "Analyze proteins";
    }
}

$("#protein-analysis-form").addEventListener("submit", submitProteinAnalysis);
$("#genome-analysis-form").addEventListener("submit", submitGenomeAnalysis);
$("#genome-include-windows").addEventListener("change", (event) => {
    const enabled = event.target.checked;
    $("#genome-window-size").disabled = !enabled;
    $("#genome-step-size").disabled = !enabled;
});
$("#genome-include-alignments").addEventListener("change", (event) => {
    $("#genome-alignment-mode").disabled = !event.target.checked;
});
$("#login-form").addEventListener("submit", (event) => {
    event.preventDefault();
    authenticate();
});

$("#password-visibility-toggle").addEventListener("click", () => {
    const passwordInput = $("#password");
    const toggle = $("#password-visibility-toggle");
    const isVisible = passwordInput.type === "text";

    passwordInput.type = isVisible ? "password" : "text";
    toggle.setAttribute("aria-label", isVisible ? "Show password" : "Hide password");
    toggle.setAttribute("aria-pressed", String(!isVisible));
    // SVG elements have no `hidden` property, so set the attribute itself.
    toggle.querySelector(".password-eye-icon").toggleAttribute("hidden", !isVisible);
    toggle.querySelector(".password-eye-off-icon").toggleAttribute("hidden", isVisible);
});

$("#logout-button").addEventListener("click", logout);
$("#create-experiment-button").addEventListener("click", createExperiment);
$("#experiment-form").addEventListener("submit", saveExperiment);
$("#cancel-experiment-form").addEventListener("click", closeExperimentForm);
$("#overview-refresh").addEventListener("click", loadWorkspace);
$("#health-refresh-button").addEventListener("click", loadServiceHealth);

$("#edit-experiment-button").addEventListener("click", () => {
    const experiment = state.selectedExperiment;
    if (!experiment || !["admin", "researcher"].includes(state.user?.role)) {
        return;
    }

    state.editingExperimentId = experiment.id;
    $("#experiment-name").value = experiment.name;
    $("#experiment-description").value = experiment.description || "";
    $("#experiment-form-title").textContent = "Edit experiment";
    $("#save-experiment-button").textContent = "Save changes";
    $("#experiment-detail").hidden = true;
    $("#experiment-form-panel").hidden = false;
    $("#experiment-name").focus();
});

document.querySelectorAll("[data-view]").forEach((button) => {
    button.addEventListener("click", () => setActiveView(button.dataset.view));
});

$("#experiment-list").addEventListener("click", (event) => {
    const button = event.target.closest("[data-experiment-id]");
    if (!button) return;
    const experiment = state.experiments.find(
        (item) => item.id === button.dataset.experimentId
    );
    if (experiment) openExperiment(experiment);
});

restoreSession();

$("#back-to-experiments").addEventListener("click", () => {
    state.selectedExperiment = null;
    $("#experiment-detail").hidden = true;
    $("#experiment-list").hidden = false;
    $("#page-title").textContent = "Experiments";
});

$("#run-form").addEventListener("submit", submitRun);
$("#run-provider").addEventListener("change", updateRunModelDefault);
$("#refresh-runs-button").addEventListener("click", loadRuns);
$("#refresh-comparison-button").addEventListener("click", loadComparison);
$("#export-comparison-button").addEventListener("click", exportComparisonReport);

$("#run-list").addEventListener("click", (event) => {
    const resultsButton = event.target.closest("[data-view-run-results]");
    if (resultsButton) {
        const run = state.runs.find(
            (item) => item.id === resultsButton.dataset.viewRunResults
        );
        if (run) renderScientificResults(run);
        return;
    }

    const cancelButton = event.target.closest("[data-cancel-run]");
    if (cancelButton) cancelRun(cancelButton.dataset.cancelRun);
});


