(() => {
    'use strict';

    const byId = id => document.getElementById(id);
    const activeStates = new Set(['queued', 'running', 'cancelling']);
    const statusLabels = {
        queued: 'Queued', running: 'Running', cancelling: 'Cancelling',
        completed: 'Completed', failed: 'Failed', cancelled: 'Cancelled', interrupted: 'Interrupted'
    };
    const phaseLabels = {
        preparing: 'Preparing', downloading: 'Downloading', exporting: 'Exporting',
        validating: 'Validating', publishing: 'Publishing', done: 'Done'
    };
    const actionLabels = { download: 'Update and publish', publish: 'Publish cached history' };
    const numberFormat = new Intl.NumberFormat('en-US');
    let snapshot = null;
    let requestPending = false;
    let mutationPending = false;
    let statusFlight = null;
    let requestFailed = false;
    let parallelismInitialized = false;
    let pollTimer = null;
    let previewPending = false;
    let previewIdentity = null;

    function selectedMode() {
        return snapshot?.capabilities.modes?.find(mode => mode.timeframe === byId('qdm-timeframe').value);
    }

    function renderMode() {
        const mode = selectedMode();
        const tick = byId('qdm-timeframe').value === 'tick';
        byId('qdm-tick-scope').hidden = !tick;
        text('qdm-download', tick ? 'Acquire full tick history' : 'Update and publish');
        text('qdm-scope', `${tick ? 'XAUUSD · real bid/ask ticks' : 'XAUUSD · M1 bars'} · UTC. Acquisition requests provider-available history. A bounded acquisition date range is not supported by this runtime; export filters are not download bounds.`);
        text('qdm-runtime', mode ? `${mode.runtime === 'isolated_tick' ? 'Separate tick runtime; the primary M1 database is preserved.' : 'Primary M1 runtime.'} ${mode.reason || (mode.configured && mode.runtime_available ? 'Runtime available.' : 'Runtime is not configured or is unavailable.')}` : 'Mode capability was not reported by the server.');
        text('qdm-action-help', tick ? 'Update acquires real ticks in the separate runtime and publishes validated bid/ask rows. Publish cached history exports existing ticks without downloading. Tick publication never replaces the M1 dataset.' : 'Update downloads M1 history, exports and validates it, then publishes it. Publish cached history only exports existing M1 bars without downloading.');
        updateControls();
    }

    function text(id, value) {
        const element = byId(id);
        const next = String(value);
        if (element.textContent !== next) element.textContent = next;
    }

    function finite(value) {
        return typeof value === 'number' && Number.isFinite(value) && value >= 0;
    }

    function bytes(value) {
        if (!finite(value)) return 'Not measured';
        if (value < 1024) return `${numberFormat.format(value)} B`;
        const units = ['KiB', 'MiB', 'GiB', 'TiB'];
        let scaled = value / 1024;
        let unit = 0;
        while (scaled >= 1024 && unit < units.length - 1) {
            scaled /= 1024;
            unit += 1;
        }
        return `${scaled.toFixed(2)} ${units[unit]}`;
    }

    function utc(value) {
        if (!value) return 'Not reported';
        const date = new Date(value);
        if (!Number.isFinite(date.getTime())) return 'Not reported';
        return date.toISOString().replace('T', ' ').replace('.000Z', ' UTC');
    }

    function elapsed(value) {
        if (!finite(value)) return 'Not measured';
        const seconds = Math.floor(value);
        const hours = Math.floor(seconds / 3600);
        const minutes = Math.floor((seconds % 3600) / 60);
        return `${hours ? `${hours}h ` : ''}${minutes}m ${seconds % 60}s`;
    }

    function activeJob() {
        const job = snapshot && snapshot.active_job;
        return job && activeStates.has(job.status) ? job : null;
    }

    function updateControls() {
        const job = activeJob();
        const mode = selectedMode();
        const unavailable = !snapshot || !mode || !mode.configured || !mode.runtime_available || snapshot.external_busy;
        const disabled = mutationPending || requestFailed || unavailable || Boolean(job);
        byId('qdm-timeframe').disabled = mutationPending || !snapshot || Boolean(job);
        byId('qdm-parallelism').disabled = disabled;
        byId('qdm-confirm-ticks').disabled = disabled;
        byId('qdm-download').disabled = disabled || (byId('qdm-timeframe').value === 'tick' && !byId('qdm-confirm-ticks').checked);
        byId('qdm-publish').disabled = disabled;
        byId('qdm-refresh').disabled = mutationPending;
        byId('qdm-cancel').hidden = !job;
        byId('qdm-cancel').disabled = mutationPending || requestFailed || !job || job.status === 'cancelling' || !snapshot.capabilities.cancel;
        byId('qdm-ticks-preview').disabled = previewPending || !snapshot?.tick_dataset;
        byId('qdm-form').setAttribute('aria-busy', String(mutationPending));
    }

    function renderStatus() {
        let message;
        const job = activeJob();
        if (job) {
            const availability = snapshot.dataset ? 'The published dataset remains available while this job runs.' : 'Data becomes available only after validation and publication succeed.';
            message = `${statusLabels[job.status]}: ${phaseLabels[job.phase] || job.phase}. ${job.status === 'cancelling' ? 'Waiting for the owned job to stop safely.' : availability}`;
        } else if (!selectedMode()?.configured) {
            message = selectedMode()?.reason || 'The selected acquisition runtime is not configured. A server administrator must configure its runtime and state directory, then refresh status.';
        } else if (!selectedMode()?.runtime_available) {
            message = selectedMode()?.reason || 'The selected runtime is unavailable. Ask a server administrator to check the installation, then refresh status.';
        } else if (snapshot.external_busy) {
            message = 'QDM is busy outside this workspace. Wait for that process to finish or close it normally, then refresh status. This page will not stop it.';
        } else if (snapshot.dataset_error) {
            message = 'Published data needs attention. Review the dataset notice below; publishing cached history can rebuild its validated index.';
        } else if (snapshot.last_job) {
            const last = snapshot.last_job;
            const endings = {
                completed: 'Validated history has been published.',
                failed: 'Review the job error below before starting another job.',
                cancelled: 'The job was cancelled. Any previously published dataset is preserved.',
                interrupted: 'The job was interrupted. Review the job details before starting another job.'
            };
            message = `${statusLabels[last.status] || last.status}. ${endings[last.status] || 'Review the latest job below.'}`;
        } else {
            message = 'Ready. Update provider history or publish bars already cached in QDM.';
        }
        text('qdm-status', message);
    }

    function renderJob(job) {
        byId('qdm-job').hidden = !job;
        byId('qdm-job-empty').hidden = Boolean(job);
        if (!job) {
            text('qdm-job-empty', 'No managed job has been recorded. Update or publish history to create one.');
            return;
        }
        text('qdm-job-state', `${statusLabels[job.status] || job.status} · ${phaseLabels[job.phase] || job.phase}`);
        text('qdm-job-message', job.message || 'No additional job message.');
        byId('qdm-job-error').hidden = !job.error;
        text('qdm-job-error', job.error ? `${job.error.code}: ${job.error.message}` : '');
        const measuredProgress = finite(job.progress_percent) && job.progress_percent <= 100;
        byId('qdm-progress').hidden = !measuredProgress;
        byId('qdm-progress-label').hidden = !measuredProgress;
        if (measuredProgress) byId('qdm-progress').value = job.progress_percent;
        text('qdm-progress-text', measuredProgress ? `${job.progress_percent.toFixed(1)}% observed for this phase.` : 'No measured percentage is available for this phase.');
        text('qdm-job-action', `${actionLabels[job.action] || job.action} · ${job.timeframe || 'M1'}`);
        text('qdm-job-parallelism', job.parallelism);
        text('qdm-job-bytes', bytes(job.materialized_bytes));
        text('qdm-job-rate', finite(job.materialized_bytes_per_second) ? `${bytes(job.materialized_bytes_per_second)}/s` : 'Not measured');
        text('qdm-job-elapsed', elapsed(job.elapsed_seconds));
        text('qdm-job-updated', utc(job.updated_at));
    }

    function renderDataset(dataset, error = null) {
        byId('qdm-dataset').hidden = !dataset;
        byId('qdm-dataset-empty').hidden = Boolean(dataset);
        byId('qdm-use-dataset').hidden = !dataset;
        byId('qdm-dataset-empty').classList.toggle('notice', Boolean(error));
        byId('qdm-dataset-empty').classList.toggle('error', Boolean(error));
        if (!dataset) {
            byId('qdm-use-dataset').removeAttribute('href');
            text('qdm-dataset-empty', error ? `${error.code}: ${error.message}` : 'No QDM dataset has been published. Update history or publish cached history to make validated bars available in the forecast workspace.');
            return;
        }
        byId('qdm-use-dataset').href = `/?dataset=${encodeURIComponent(dataset.file_id)}`;
        text('qdm-dataset-market', `${dataset.symbol} / ${dataset.timeframe}`);
        text('qdm-dataset-rows', numberFormat.format(dataset.rows));
        text('qdm-dataset-start', utc(dataset.start_date));
        text('qdm-dataset-end', utc(dataset.end_date));
        text('qdm-dataset-bytes', bytes(dataset.bytes));
        text('qdm-dataset-indexed', dataset.indexed ? 'Available' : 'Not available');
        text('qdm-dataset-id', dataset.file_id);
        text('qdm-dataset-sha', dataset.sha256);
        text('qdm-volume-policy', dataset.volume_policy === 'unknown_unit_omitted_raw_preserved'
            ? 'Model input: OHLC only. The raw export retains source volume.'
            : `Volume policy: ${dataset.volume_policy}`);
        const notes = byId('qdm-quality-notes');
        notes.replaceChildren();
        for (const issue of dataset.quality_issues) {
            const item = document.createElement('li');
            item.textContent = issue;
            notes.appendChild(item);
        }
        if (!dataset.quality_issues.length) {
            const item = document.createElement('li');
            item.textContent = 'The publisher reported no additional quality issues. This is not proof of complete calendar coverage.';
            notes.appendChild(item);
        }
    }

    function renderTicks(dataset, error = null) {
        byId('qdm-ticks').hidden = !dataset;
        byId('qdm-ticks-empty').hidden = Boolean(dataset);
        byId('qdm-train-ticks').hidden = !dataset;
        text('qdm-ticks-empty', error ? `${error.code}: ${error.message}` : 'No real tick dataset is published. Select Real bid/ask ticks above to inspect the required runtime and supported acquisition range.');
        byId('qdm-ticks-empty').classList.toggle('notice', Boolean(error));
        byId('qdm-ticks-empty').classList.toggle('error', Boolean(error));
        if (!dataset) { byId('qdm-train-ticks').removeAttribute('href'); return; }
        byId('qdm-train-ticks').href = `/training?dataset=${encodeURIComponent(dataset.file_id)}`;
        text('qdm-ticks-rows', numberFormat.format(dataset.rows));
        text('qdm-ticks-start', utc(dataset.start_date));
        text('qdm-ticks-end', utc(dataset.end_date));
        text('qdm-ticks-basis', dataset.price_basis || 'Not established');
        text('qdm-ticks-bytes', bytes(dataset.bytes));
        text('qdm-ticks-volume', 'Side volumes are not exported; no liquidity is inferred.');
        text('qdm-ticks-id', dataset.file_id);
        text('qdm-ticks-sha', dataset.sha256);
        if (previewIdentity && previewIdentity !== dataset.sha256) {
            byId('qdm-ticks-table').hidden = true;
            byId('qdm-ticks-body').replaceChildren();
            text('qdm-ticks-preview-status', 'Published tick identity changed. Load a fresh preview.');
            previewIdentity = null;
        }
    }

    async function loadTickPreview() {
        if (previewPending || !snapshot?.tick_dataset) return;
        previewPending = true;
        updateControls();
        text('qdm-ticks-preview-status', 'Loading a bounded preview of actual published ticks…');
        try {
            const result = await request('/api/qdm/ticks?limit=20');
            if (!result.dataset || result.dataset.sha256 !== snapshot.tick_dataset.sha256) throw new Error('Tick dataset changed. Refresh status before loading another preview.');
            const body = byId('qdm-ticks-body');
            body.replaceChildren();
            for (const tick of result.rows) {
                const row = document.createElement('tr');
                for (const value of [utc(tick.timestamps), tick.bid, tick.ask, tick.bid_volume, tick.ask_volume]) {
                    const cell = document.createElement('td');
                    cell.textContent = value === null || value === undefined ? 'Not reported' : String(value);
                    row.append(cell);
                }
                body.append(row);
            }
            previewIdentity = result.dataset.sha256;
            byId('qdm-ticks-table').hidden = !result.rows.length;
            text('qdm-ticks-preview-status', result.rows.length ? `${result.rows.length} actual tick rows shown. This bounded preview is not a coverage or liquidity assessment.` : 'The published tick reader returned no rows.');
        } catch (error) {
            byId('qdm-ticks-table').hidden = true;
            text('qdm-ticks-preview-status', `${error.message} No preview is shown. Refresh status or retry loading the preview.`);
        } finally { previewPending = false; updateControls(); }
    }

    function render() {
        const limits = snapshot.parallelism;
        const input = byId('qdm-parallelism');
        input.min = limits.minimum;
        input.max = limits.maximum;
        if (!parallelismInitialized) {
            input.value = limits.default;
            parallelismInitialized = true;
        }
        text('qdm-parallelism-help', `Allowed: ${limits.minimum}–${limits.maximum}. Server default: ${limits.default}. Controls QDM download connection pools, not CPU cores. Publishing cached history does not download new bars.`);
        renderStatus();
        renderJob(activeJob() || snapshot.last_job);
        renderDataset(snapshot.dataset, snapshot.dataset_error);
        renderTicks(snapshot.tick_dataset, snapshot.tick_dataset_error);
        renderMode();
        updateControls();
    }

    function stopPolling() {
        window.clearTimeout(pollTimer);
        pollTimer = null;
    }

    function schedulePolling() {
        stopPolling();
        if (!document.hidden && !requestPending && !mutationPending && !requestFailed && activeJob()) {
            pollTimer = window.setTimeout(refreshStatus, 2000);
        }
    }

    async function request(path, body) {
        const controller = new AbortController();
        const timeout = window.setTimeout(() => controller.abort(), 20000);
        try {
            const options = { signal: controller.signal, headers: { Accept: 'application/json' }, cache: 'no-store' };
            if (body !== undefined) {
                options.method = 'POST';
                options.headers['Content-Type'] = 'application/json';
                options.body = JSON.stringify(body);
            }
            const response = await fetch(path, options);
            const payload = await response.json().catch(() => null);
            if (!response.ok) {
                const error = payload && payload.error;
                const message = typeof error === 'string' ? error : error && error.message;
                throw new Error(message || `Server returned HTTP ${response.status}.`);
            }
            if (!payload) throw new Error('The server did not return a JSON response.');
            return payload;
        } catch (error) {
            if (error.name === 'AbortError') throw new Error('The server did not respond within 20 seconds.');
            throw error;
        } finally {
            window.clearTimeout(timeout);
        }
    }

    function showRequestError(error, mutation) {
        requestFailed = true;
        text('qdm-error', `${error.message} ${mutation ? 'The request may have reached the server. Refresh status before taking another action.' : 'Automatic polling is stopped. Refresh status to reconnect; any server job may still be running.'}`);
        byId('qdm-error').hidden = false;
        text('qdm-status', 'Status unavailable. Displayed observations may be out of date.');
        if (!snapshot) {
            text('qdm-job-empty', 'Job history could not be loaded. Refresh status to try again.');
            text('qdm-dataset-empty', 'Published dataset metadata could not be loaded. Refresh status to try again.');
        }
    }

    function beginRequest(message) {
        stopPolling();
        requestPending = true;
        byId('qdm-error').hidden = true;
        if (message) text('qdm-status', message);
        updateControls();
    }

    function finishRequest() {
        requestPending = false;
        updateControls();
        schedulePolling();
    }

    function refreshStatus() {
        if (requestPending || mutationPending) return statusFlight;
        beginRequest(requestFailed ? 'Reconnecting to QDM status…' : null);
        statusFlight = (async () => {
            try {
                snapshot = await request('/api/qdm/status');
                requestFailed = false;
                render();
            } catch (error) {
                showRequestError(error, false);
            } finally {
                statusFlight = null;
                finishRequest();
            }
        })();
        return statusFlight;
    }

    async function mutate(path, body, message) {
        if (mutationPending || requestFailed) return;
        mutationPending = true;
        stopPolling();
        text('qdm-status', message);
        updateControls();
        try {
            if (statusFlight) await statusFlight;
            if (requestFailed) return;
            beginRequest(message);
            const result = await request(path, body);
            const job = result.job;
            snapshot.active_job = activeStates.has(job.status) ? job : null;
            snapshot.last_job = job;
            if (job.dataset) {
                if (job.timeframe === 'tick') snapshot.tick_dataset = job.dataset;
                else snapshot.dataset = job.dataset;
            }
            requestFailed = false;
            render();
        } catch (error) {
            showRequestError(error, true);
        } finally {
            mutationPending = false;
            finishRequest();
        }
    }

    byId('qdm-form').addEventListener('submit', event => {
        event.preventDefault();
        const action = event.submitter ? event.submitter.value : 'download';
        if (action !== 'download' && action !== 'publish') return;
        if (byId(`qdm-${action}`).disabled || !byId('qdm-form').reportValidity()) return;
        const parallelism = byId('qdm-parallelism').valueAsNumber;
        if (!Number.isInteger(parallelism)) return;
        void mutate('/api/qdm/jobs', { action, symbol: 'XAUUSD', parallelism, timeframe: byId('qdm-timeframe').value }, `Requesting ${actionLabels[action].toLowerCase()}…`);
    });

    byId('qdm-cancel').addEventListener('click', () => {
        const job = activeJob();
        if (!job || byId('qdm-cancel').disabled) return;
        void mutate(`/api/qdm/jobs/${encodeURIComponent(job.id)}/cancel`, {}, 'Requesting cancellation. Waiting for the server to confirm…');
    });

    byId('qdm-timeframe').addEventListener('change', () => { byId('qdm-confirm-ticks').checked = false; renderMode(); if (!requestFailed) renderStatus(); });
    byId('qdm-confirm-ticks').addEventListener('change', updateControls);
    byId('qdm-ticks-preview').addEventListener('click', loadTickPreview);
    byId('qdm-refresh').addEventListener('click', refreshStatus);
    document.addEventListener('visibilitychange', () => {
        stopPolling();
        if (!document.hidden && activeJob() && !requestFailed) void refreshStatus();
    });
    void refreshStatus();
})();
