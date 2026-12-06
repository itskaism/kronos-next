(() => {
    'use strict';
    const byId = id => document.getElementById(id);
    const activeStates = new Set(['queued', 'preparing', 'training', 'evaluating', 'pause_requested']);
    const labels = { queued: 'Queued', preparing: 'Preparing data', training: 'Training on CUDA', evaluating: 'Evaluating held-out forecasts', pause_requested: 'Pause requested', paused: 'Paused at checkpoint', interrupted: 'Interrupted', completed: 'Completed', rejected: 'No eligible checkpoint', validation_rejected: 'No eligible checkpoint', failed: 'Failed', cancelled: 'Cancelled' };
    const integerFields = ['epochs', 'batch_size', 'lookback', 'horizon', 'seed', 'windows_per_timeframe', 'evaluation_origins_per_timeframe', 'max_replays_per_window', 'validation_windows_per_timeframe', 'validation_origins_per_timeframe', 'early_stopping_patience', 'validation_interval_steps', 'trainable_layers'];
    const numericFields = [...integerFields, 'learning_rate', 'early_stopping_min_delta', 'max_validation_regression'];
    const cutoffFields = ['train_end', 'validation_end', 'test_end'];
    const field = name => byId(`training-${name.replaceAll('_', '-')}`);
    let snapshot = null;
    let statusFlight = null;
    let mutationPending = false;
    let requestFailed = false;
    let pollTimer = null;
    let initialized = false;
    let datasetSignature = '';
    let modelSignature = '';
    let provenanceSignature = '';
    let evaluationSignature = '';
    let frameDataSignature = '';
    let selectionSignature = '';
    let datasetSelectionError = '';

    function text(id, value) {
        const element = byId(id);
        const next = String(value);
        if (element.textContent !== next) element.textContent = next;
    }
    function finite(value) { return typeof value === 'number' && Number.isFinite(value); }
    function measured(value) { return finite(value) ? new Intl.NumberFormat('en-US', { maximumFractionDigits: 6 }).format(value) : 'Not reported'; }
    function withInterval(value, interval) {
        if (!finite(value)) return 'Not reported';
        return Array.isArray(interval) && interval.length === 2 && interval.every(finite)
            ? `${measured(value)} (${measured(interval[0])} to ${measured(interval[1])})` : measured(value);
    }
    function utc(value) {
        const date = value ? new Date(value) : null;
        return date && Number.isFinite(date.getTime()) ? date.toISOString().replace('T', ' ').replace('.000Z', ' UTC') : 'Not reported';
    }
    function localUTC(value) {
        const date = value ? new Date(value) : null;
        return date && Number.isFinite(date.getTime()) ? date.toISOString().slice(0, 19) : '';
    }
    function activeJob() { return snapshot?.active_job && activeStates.has(snapshot.active_job.status) ? snapshot.active_job : null; }
    function latestJob() { return activeJob() || snapshot?.last_job; }
    function selectedDataset() { return snapshot?.datasets.find(item => item.file_id === field('dataset').value); }
    function selectedTimeframes() { return Array.from(byId('training-timeframes').querySelectorAll('input:checked'), input => input.value); }
    function evidence(container, value) {
        container.replaceChildren();
        for (const [key, item] of Object.entries(value || {})) {
            const term = document.createElement('dt');
            term.textContent = key.replaceAll('_', ' ');
            const definition = document.createElement('dd');
            if (item !== null && typeof item === 'object') {
                const nested = document.createElement('dl');
                nested.className = 'evidence';
                evidence(nested, item);
                definition.append(nested);
            } else definition.textContent = item == null ? 'Not reported' : String(item);
            container.append(term, definition);
        }
    }
    function options(name, values, label) {
        const select = field(name);
        select.replaceChildren();
        for (const value of values) {
            const option = document.createElement('option');
            option.value = value;
            option.textContent = label ? label(value) : value;
            select.append(option);
        }
    }
    function updateControls() {
        const active = activeJob();
        const ready = snapshot?.capabilities.ready && snapshot.capabilities.cuda_available;
        const blocked = mutationPending || requestFailed || !ready || Boolean(active);
        byId('training-fields').disabled = blocked;
        byId('training-start').disabled = blocked || !selectedDataset()?.ready || !selectedTimeframes().length;
        byId('training-refresh').disabled = mutationPending || Boolean(statusFlight);
        byId('training-refresh').setAttribute('aria-busy', String(Boolean(statusFlight)));
        text('training-refresh', statusFlight ? 'Refreshing status…' : 'Refresh status');
        byId('training-cancel').hidden = !active;
        text('training-cancel', active?.status === 'queued' ? 'Cancel queued job' : 'Pause at checkpoint');
        byId('training-cancel').disabled = mutationPending || requestFailed || !active || active.status === 'pause_requested';
        const resumable = latestJob()?.resumable && ['paused', 'interrupted'].includes(latestJob().status);
        byId('training-resume').hidden = !resumable;
        byId('training-resume').disabled = mutationPending || requestFailed || !snapshot?.capabilities.cuda_available || Boolean(active) || !resumable;
        byId('training-form').setAttribute('aria-busy', String(mutationPending));
    }
    function renderDatasetInfo() {
        const dataset = selectedDataset();
        byId('training-dataset-error').hidden = !datasetSelectionError;
        text('training-dataset-error', datasetSelectionError);
        field('dataset').setAttribute('aria-invalid', String(Boolean(datasetSelectionError)));
        text('training-dataset-info', dataset ? `${dataset.source} · ${measured(dataset.rows)} source rows · ${utc(dataset.first_timestamp)} to ${utc(dataset.last_timestamp)}. Quote basis: ${dataset.quote_basis || 'not established'}. Volume: ${dataset.volume_semantics || 'not established'}. ${dataset.ready ? 'Eligible for server-side preparation.' : `Not ready: ${(dataset.reasons || []).join(' ') || 'Source eligibility is not established.'}`}` : 'No published source is selected. Acquire history in Historical data, then refresh status.');
        updateControls();
    }
    function renderConfiguration() {
        const { capabilities, defaults, bounds, datasets } = snapshot;
        if (!initialized) {
            const choices = byId('training-timeframes');
            choices.replaceChildren();
            for (const name of capabilities.timeframes) {
                const label = document.createElement('label');
                label.className = 'timeframe-choice';
                const input = document.createElement('input');
                input.type = 'checkbox'; input.name = 'timeframes'; input.value = name;
                input.checked = defaults.timeframes.includes(name);
                input.setAttribute('aria-describedby', 'training-timeframes-help');
                label.append(input, document.createTextNode(name));
                choices.append(label);
            }
            options('mode', capabilities.modes, mode => mode === 'lora' ? 'Shared LoRA (pretrained)' : 'Full shared predictor (pretrained)');
            field('mode').value = defaults.mode;
            field('lr_schedule').value = defaults.lr_schedule || 'onecycle';
            for (const name of numericFields) {
                const input = field(name);
                input.min = bounds[name][0];
                input.max = bounds[name][1];
                input.step = integerFields.includes(name) ? '1' : 'any';
                input.value = defaults[name];
                const range = document.createElement('span');
                range.className = 'control-bounds';
                range.textContent = ` (${bounds[name][0]} to ${bounds[name][1]})`;
                input.labels[0].append(range);
            }
            field('evaluate_test').checked = defaults.evaluate_test === true;
            for (const name of cutoffFields) field(name).value = localUTC(defaults[name]);
            initialized = true;
        }
        const signature = JSON.stringify(datasets.map(item => [item.file_id, item.source, item.ready]));
        if (signature !== datasetSignature) {
            const previous = field('dataset').value;
            field('dataset').replaceChildren();
            const empty = document.createElement('option');
            empty.value = '';
            empty.textContent = datasets.length ? 'Select published source' : 'No published source available';
            field('dataset').append(empty);
            for (const dataset of datasets) {
                const option = document.createElement('option');
                option.value = dataset.file_id;
                option.textContent = `${dataset.source} · ${dataset.file_id}${dataset.ready ? '' : ' · Not ready'}`;
                field('dataset').append(option);
            }
            const linkedFile = new URLSearchParams(window.location.search).get('dataset');
            const initialSelection = !datasetSignature;
            const requestedFile = previous || (initialSelection ? linkedFile : null);
            const selected = requestedFile !== null
                ? datasets.find(item => item.file_id === requestedFile)
                : initialSelection ? datasets.find(item => item.source === defaults.source) : null;
            if (requestedFile !== null && !selected) {
                datasetSelectionError = 'The linked or previously selected dataset is no longer available. No replacement has been selected. Choose a published source explicitly before starting training.';
            }
            if (selected) {
                datasetSelectionError = '';
                field('dataset').value = selected.file_id;
                if (!previous && linkedFile) field('test_end').value = localUTC(selected.available_through);
            }
            datasetSignature = signature;
        }
        const reasons = byId('training-reasons');
        const reasonText = (capabilities.reasons || []).join('\n');
        if (reasons.dataset.signature !== reasonText) {
            reasons.replaceChildren();
            for (const reason of capabilities.reasons || []) { const item = document.createElement('li'); item.textContent = reason; reasons.append(item); }
            reasons.dataset.signature = reasonText;
        }
        const active = activeJob();
        const job = latestJob();
        let statusMessage;
        if (active) {
            statusMessage = `${labels[active.status] || active.status}. Forecasting may be unavailable while the training worker owns CUDA.`;
        } else if (job && ['failed', 'cancelled', 'interrupted', 'paused', 'completed', 'rejected', 'validation_rejected'].includes(job.status)) {
            const error = typeof job.error === 'string' ? job.error : job.error?.message;
            const outcome = {
                failed: 'Training failed. Review the job error and provenance before starting another job.',
                cancelled: 'Training was cancelled. No completed model is implied by a partial run.',
                interrupted: 'Training was interrupted. Resume is available only when the server reports a recoverable frozen checkpoint and CUDA is available.',
                paused: 'Training is paused at a checkpoint. Resume uses the frozen job data and settings, not the source selected for a new job.',
                completed: job.evaluation?.status === 'not_run'
                    ? 'Training completed with a validation-selected checkpoint. The held-out report was not run; this is not an error. Review validation evidence before selecting the model.'
                    : 'The latest job completed. Review its checkpoint selection and held-out report before explicitly selecting that registered model.',
                rejected: 'Training finished without an eligible validation checkpoint. No trained model was registered; this is a selection outcome, not a training crash.',
                validation_rejected: 'Training finished without an eligible validation checkpoint. No trained model was registered; this is a selection outcome, not a training crash.'
            };
            statusMessage = `${outcome[job.status]}${error ? ` ${error}` : ''}`;
        } else {
            statusMessage = capabilities.ready && capabilities.cuda_available
                ? 'CUDA and pretrained checkpoints are ready. Review the source and split before starting a new job.'
                : 'New training is unavailable. Resolve the reported server configuration, checkpoint or CUDA requirements, then refresh status.';
        }
        text('training-status', statusMessage);
        renderDatasetInfo();
    }
    function renderJob() {
        const job = latestJob();
        byId('training-job').hidden = !job;
        byId('training-job-empty').hidden = Boolean(job);
        if (!job) { text('training-job-empty', 'No managed training job has been recorded. Choose an eligible dataset and start CUDA fine-tuning.'); return; }
        text('training-job-state', `${labels[job.status] || job.status} · ${job.stage || 'No stage reported'}`);
        byId('training-job-error').hidden = !job.error;
        text('training-job-error', job.error ? (typeof job.error === 'string' ? job.error : job.error.message) : '');
        const progress = job.progress || {};
        const hasProgress = finite(progress.optimizer_step) && progress.optimizer_step >= 0 && finite(progress.total_steps) && progress.total_steps > 0 && progress.optimizer_step <= progress.total_steps;
        byId('training-progress').hidden = !hasProgress;
        byId('training-progress-label').hidden = !hasProgress;
        if (hasProgress) { byId('training-progress').max = progress.total_steps; byId('training-progress').value = progress.optimizer_step; }
        text('training-progress-text', hasProgress ? `${measured(progress.optimizer_step)} of ${measured(progress.total_steps)} optimizer steps observed. Evaluation and publication status are reported separately.` : 'No measured total is available for this stage.');
        text('training-epoch', `${measured(progress.epoch)} / ${measured(progress.epochs)}`);
        text('training-step', measured(progress.optimizer_step));
        text('training-loss', measured(progress.train_loss));
        const selection = job.validation || progress.forecast_selection;
        const forecastPolicy = String(selection?.policy || '').startsWith('validation-price-') || job.settings?.validation_windows_per_timeframe !== undefined;
        const latestSelection = selection?.history?.at(-1);
        text('training-validation-loss-label', forecastPolicy ? 'Validation CE diagnostic' : 'Historical validation loss');
        text('training-validation-loss', measured(forecastPolicy ? latestSelection?.ce?.macro : progress.validation_loss));
        text('training-updated', utc(job.updated_at));
        text('training-checkpoint-step', measured(job.checkpoint?.step));
        renderFrameData(job);
        renderSelection(job, selection);
        const provenance = { job_id: job.id, settings: job.settings, data: job.data, checkpoint: job.checkpoint };
        const signature = JSON.stringify(provenance);
        if (signature !== provenanceSignature) { evidence(byId('training-provenance'), provenance); provenanceSignature = signature; }
    }
    function renderFrameData(job) {
        const frames = job.data?.frames;
        byId('training-frame-data').hidden = !frames;
        if (!frames) return;
        const selection = job.validation || job.progress?.forecast_selection;
        const forecastPolicy = String(selection?.policy || '').startsWith('validation-price-') || job.settings?.validation_windows_per_timeframe !== undefined;
        const losses = forecastPolicy ? selection?.history?.at(-1)?.ce?.per_timeframe || {} : job.progress?.validation_loss_by_timeframe || {};
        const signature = JSON.stringify([frames, losses]);
        text('training-frame-loss-label', forecastPolicy ? 'Validation CE diagnostic' : 'Historical validation loss');
        if (signature === frameDataSignature) return;
        text('training-frame-data-summary', `${Object.keys(frames).length} timeframes feed one shared model. Counts describe observed bars, not complete exchange-calendar coverage. Replayed training windows do not increase independent evidence.`);
        const body = byId('training-frame-data-rows');
        body.replaceChildren();
        const diagnostics = {};
        for (const name of job.data.timeframes) {
            const frame = frames[name];
            const row = document.createElement('tr');
            const heading = document.createElement('th'); heading.scope = 'row'; heading.textContent = name; row.append(heading);
            const counts = frame.split_counts || {};
            const sampling = frame.sampling || {};
            for (const value of [measured(frame.rows), `${measured(counts.train)} / ${measured(counts.validation)} / ${measured(counts.test)}`, `${measured(frame.lookback)} / ${measured(frame.horizon)}`, `${measured(sampling.train_sampled_unique_windows)} / ${measured(sampling.train_replay_windows)}`, measured(sampling.validation_sampled_windows), measured(losses[name])]) {
                const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
            }
            body.append(row);
            diagnostics[name] = { sampling: frame.sampling, aggregation: frame.aggregation, excluded_bins: frame.excluded_bins };
        }
        evidence(byId('training-frame-sampling'), diagnostics);
        frameDataSignature = signature;
    }
    function renderSelection(job, report) {
        byId('training-selection').hidden = !report;
        byId('training-selection-empty').hidden = Boolean(report);
        if (!report) {
            text('training-selection-empty', job.settings?.validation_windows_per_timeframe === undefined
                ? 'Historical job: its original validation-loss selection is preserved. No price-validation selection report was recorded.'
                : activeStates.has(job.status)
                    ? 'Waiting for the frozen validation cohort and untouched pretrained baseline. No checkpoint has been accepted yet.'
                    : 'No price-validation selection report was recorded for this job. Review its stage and job error; no acceptance is implied.');
            return;
        }
        const signature = JSON.stringify([job.id, job.status, report]);
        if (signature === selectionSignature) return;
        selectionSignature = signature;
        const history = report.history || [];
        const latest = history.at(-1);
        const selected = history.find(item => item.epoch === report.selected_epoch && item.accepted);
        const accepted = report.status === 'accepted';
        const terminal = ['completed', 'rejected', 'validation_rejected'].includes(job.status);
        const outcome = accepted
            ? 'Accepted validation checkpoint. Later epochs do not replace it unless they satisfy every guard and the minimum improvement.'
            : terminal
                ? 'Rejected: no eligible validation checkpoint. No trained model was registered. This is not a training crash.'
                : 'No accepted checkpoint yet. The untouched pretrained baseline is not published as a trained model.';
        text('training-selection-status', `${outcome}${report.stopped_early ? ` Early stopped after ${measured(report.epochs_completed)} completed epoch${report.epochs_completed === 1 ? '' : 's'}.` : ''}${report.stop_reason ? ` Reason: ${report.stop_reason.replaceAll('_', ' ')}.` : ''}`);
        text('training-selected-epoch', report.selected_epoch == null ? 'None' : measured(report.selected_epoch));
        text('training-selected-step', report.selected_step == null ? 'None' : measured(report.selected_step));
        text('training-selected-score', report.best_score == null ? 'None' : measured(report.best_score));
        text('training-selected-persistence', report.best_score == null ? 'None'
            : finite(report.persistence_score) ? `${measured(report.persistence_score)}${report.beats_persistence ? ' (beats last-close)' : ' (does not beat last-close)'}` : 'Not reported');
        text('training-completed-epochs', measured(report.epochs_completed));
        text('training-selection-metrics-label', latest
            ? `Latest evaluated candidate: epoch ${measured(latest.epoch)}. ${selected && selected !== latest ? `Selected epoch ${measured(selected.epoch)} is also shown below.` : 'All reported timeframes are shown below.'}`
            : 'The untouched pretrained baseline is recorded; candidate forecasts have not been reported yet.');
        const body = byId('training-selection-rows');
        body.replaceChildren();
        const candidates = latest ? (selected && selected !== latest ? [selected, latest] : [latest]) : [];
        for (const candidate of candidates) {
            for (const [name, result] of Object.entries(candidate.per_timeframe || {})) {
                const row = document.createElement('tr');
                const heading = document.createElement('th'); heading.scope = 'row';
                heading.textContent = `${name} · epoch ${candidate.epoch}${candidate === selected ? ' (selected)' : ' (latest)'}`;
                row.append(heading);
                const evidenceText = result.scored === true
                    ? 'Scored: at least 32 frozen origins.'
                    : result.scored === false
                        ? 'Exploratory: fewer than 32 origins; reported, never enforced.'
                        : result.low_evidence
                            ? `Sparse evidence: ${result.low_evidence_reason || 'limited validation origins.'}`
                            : 'Bounded cohort; not exhaustive evidence.';
                for (const value of [measured(result.mae), measured(result.baseline_mae), measured(result.persistence_mae),
                    withInterval(result.score, result.score_ci95), withInterval(result.persistence_score, result.persistence_score_ci95),
                    `${measured(result.origin_count)} / ${measured(report.baseline?.sample_count)}`, evidenceText]) {
                    const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
                }
                body.append(row);
            }
        }
        if (!body.children.length) {
            const row = document.createElement('tr'); const cell = document.createElement('td');
            cell.colSpan = 8; cell.textContent = 'No candidate forecast metrics have been reported yet.'; row.append(cell); body.append(row);
        }
        const historyBody = byId('training-selection-history');
        historyBody.replaceChildren();
        for (const item of history) {
            const row = document.createElement('tr');
            const heading = document.createElement('th'); heading.scope = 'row'; heading.textContent = measured(item.epoch); row.append(heading);
            for (const value of [
                item.eligible ? 'Yes' : 'No',
                item.accepted ? 'Accepted improvement' : item.eligible ? 'Not selected: insufficient improvement' : 'Rejected',
                withInterval(item.score, item.score_ci95), withInterval(item.persistence_score, item.persistence_score_ci95),
                measured(item.ce?.macro),
                item.rejections?.length ? item.rejections.join('; ') : 'None',
                item.warnings?.length ? item.warnings.join('; ') : 'None'
            ]) { const cell = document.createElement('td'); cell.textContent = value; row.append(cell); }
            historyBody.append(row);
        }
        if (!history.length) {
            const row = document.createElement('tr'); const cell = document.createElement('td');
            cell.colSpan = 8; cell.textContent = 'No candidate decisions have been reported yet.'; row.append(cell); historyBody.append(row);
        }
        evidence(byId('training-selection-evidence'), report);
    }
    function evaluationTable(name, result) {
        const section = document.createElement('section');
        const heading = document.createElement('h3'); heading.textContent = name; section.append(heading);
        const summary = document.createElement('p');
        summary.textContent = `${measured(result.origin_count)} held-out origins · ${measured(result.sample_count)} sampled paths per origin per model. MAE change (trained minus baseline): ${measured(result.mae_delta)}.`;
        section.append(summary);
        if (name === 'MN1' || result.low_evidence) {
            const warning = document.createElement('p'); warning.className = 'notice';
            warning.textContent = 'Low evidence: few independent held-out origins. Replaying training windows or sampling more forecast paths does not create more historical observations.';
            section.append(warning);
        }
        if (result.limitations) {
            const limitations = document.createElement('p'); limitations.className = 'muted';
            limitations.textContent = Array.isArray(result.limitations) ? result.limitations.join(' ') : result.limitations;
            section.append(limitations);
        }
        const region = document.createElement('div'); region.className = 'table-scroll'; region.tabIndex = 0;
        region.setAttribute('role', 'region'); region.setAttribute('aria-label', `${name} baseline and trained metrics`);
        const table = document.createElement('table');
        const caption = document.createElement('caption'); caption.textContent = `${name}: identical held-out origins and targets`; table.append(caption);
        const head = document.createElement('thead'); const header = document.createElement('tr');
        for (const label of ['Metric', 'Untouched pretrained', 'Fine-tuned']) {
            const cell = document.createElement('th'); cell.scope = 'col'; cell.textContent = label; header.append(cell);
        }
        head.append(header); table.append(head);
        const body = document.createElement('tbody');
        for (const [key, label] of [['mae', 'Mean absolute error'], ['rmse', 'Root mean square error'], ['directional_accuracy', 'Directional accuracy (fraction)']]) {
            const row = document.createElement('tr');
            const cell = document.createElement('th'); cell.scope = 'row'; cell.textContent = label; row.append(cell);
            for (const variant of ['baseline', 'trained']) {
                const value = document.createElement('td'); value.textContent = measured(result[variant]?.[key]); row.append(value);
            }
            body.append(row);
        }
        table.append(body); region.append(table); section.append(region);
        return section;
    }
    function renderEvaluation() {
        const job = latestJob();
        const evaluation = job?.evaluation;
        const notRun = evaluation?.status === 'not_run';
        const hasEvaluation = Boolean(evaluation) && !notRun;
        byId('training-evaluation').hidden = !hasEvaluation;
        byId('training-evaluation-empty').hidden = hasEvaluation;
        text('training-evaluation-empty', notRun
            ? `Held-out report not run: ${evaluation.reason || 'disabled for this development run'}. Validation selection is reported separately; this is not an error.`
            : !job ? 'No training job is recorded. Held-out reporting is optional and off by default for new jobs.'
                : job.settings?.evaluate_test === false ? 'Held-out reporting is disabled for this development run. Only validation data can select the checkpoint.'
                    : ['rejected', 'validation_rejected'].includes(job.status) ? 'Held-out report not run: no eligible checkpoint was selected.'
                        : job.status === 'evaluating' ? 'Held-out comparison is running for the selected checkpoint.'
                            : 'No completed held-out report is recorded for this job. Review the job state; no test result is implied.');
        if (hasEvaluation) {
            text('training-evaluation-summary', evaluation.per_timeframe
                ? 'One shared trained checkpoint, evaluated separately for each timeframe. Review every timeframe; an aggregate cannot establish performance on sparse monthly history. The previously used 2026 holdout is report-only, not fresh generalization evidence.'
                : 'Historical single-timeframe evaluation. These results retain their original settings and checkpoint identity.');
            const signature = JSON.stringify(evaluation);
            if (signature !== evaluationSignature) {
                const results = byId('training-timeframe-results');
                results.replaceChildren();
                const frames = evaluation.per_timeframe || { [job.settings?.timeframe || 'Historical timeframe']: evaluation };
                const names = evaluation.per_timeframe ? job.settings.timeframes : Object.keys(frames);
                for (const name of names) results.append(evaluationTable(name, frames[name]));
                evidence(byId('training-evaluation-identity'), evaluation);
                evaluationSignature = signature;
            }
        }
        const models = snapshot.completed_models || {};
        const signature = JSON.stringify(models);
        text('training-models-empty', 'No model is registered. New jobs must pass validation checkpoint selection; the optional held-out report is not required.');
        byId('training-models-empty').hidden = Object.keys(models).length > 0;
        if (signature !== modelSignature) {
            const list = byId('training-models'); list.replaceChildren();
            for (const [id, model] of Object.entries(models)) {
                const item = document.createElement('li');
                const label = document.createElement('strong'); label.textContent = model.label || id;
                const identity = document.createElement('p'); identity.className = 'identity'; identity.textContent = `Checkpoint SHA-256: ${model.checkpoint_sha256 || 'Not reported'} · ${model.mode} · Tokenizer: ${model.tokenizer_policy}`;
                item.append(label, identity);
                const files = model.file_ids || (model.file_id ? { [model.timeframes?.[0] || 'Historical dataset']: model.file_id } : {});
                if (Object.keys(files).length) {
                    const selectId = `trained-model-dataset-${id}`;
                    const selectLabel = document.createElement('label'); selectLabel.htmlFor = selectId; selectLabel.textContent = 'Timeframe dataset for this model';
                    const select = document.createElement('select'); select.id = selectId; select.className = 'model-timeframe-select';
                    for (const name of model.timeframes || Object.keys(files)) {
                        const option = document.createElement('option'); option.value = files[name]; option.textContent = name; select.append(option);
                    }
                    if (Object.values(files).includes(model.file_id)) select.value = model.file_id;
                    const link = document.createElement('a'); link.textContent = 'Use trained model';
                    const updateLink = () => {
                        link.href = `/?training=${encodeURIComponent(id)}&dataset=${encodeURIComponent(select.value)}`;
                        link.setAttribute('aria-label', `Use trained model: ${model.label || id}, ${select.selectedOptions[0].textContent}`);
                    };
                    updateLink(); select.addEventListener('change', updateLink);
                    item.append(selectLabel, select, link);
                }
                if (model.evaluation?.status === 'not_run') {
                    const note = document.createElement('p'); note.textContent = `Held-out report not run: ${model.evaluation.reason || 'disabled for this development run.'}`; item.append(note);
                } else if (model.evaluation) {
                    const details = document.createElement('details'); const summary = document.createElement('summary'); summary.textContent = 'Held-out comparison and identity'; const data = document.createElement('dl'); data.className = 'evidence'; evidence(data, model.evaluation); details.append(summary, data); item.append(details);
                }
                list.append(item);
            }
            modelSignature = signature;
        }
    }
    function render() { renderConfiguration(); renderJob(); renderEvaluation(); updateControls(); }
    function stopPolling() { window.clearTimeout(pollTimer); pollTimer = null; }
    function schedulePolling() {
        stopPolling();
        if (!document.hidden && !statusFlight && !mutationPending && !requestFailed && activeJob()) pollTimer = window.setTimeout(refreshStatus, 2000);
    }
    async function request(path, body) {
        const controller = new AbortController();
        const timer = window.setTimeout(() => controller.abort(), 20000);
        try {
            const options = { signal: controller.signal, cache: 'no-store', headers: { Accept: 'application/json' } };
            if (body !== undefined) { options.method = 'POST'; options.headers['Content-Type'] = 'application/json'; options.body = JSON.stringify(body); }
            const response = await fetch(path, options);
            const result = await response.json().catch(() => null);
            if (!response.ok) throw new Error((typeof result?.error === 'string' ? result.error : result?.error?.message) || `Server returned HTTP ${response.status}.`);
            if (!result) throw new Error('The server did not return JSON.');
            return result;
        } catch (error) { if (error.name === 'AbortError') throw new Error('The server did not respond within 20 seconds.'); throw error; }
        finally { window.clearTimeout(timer); }
    }
    function showError(error, mutation) {
        requestFailed = true;
        text('training-error', `${error.message} ${mutation ? 'The request may have reached the server. Refresh status before another action.' : 'Automatic polling is stopped. Refresh status to reconnect; a server job may still be running.'}`);
        byId('training-error').hidden = false;
        text('training-status', 'Status unavailable. Displayed observations may be out of date.');
        if (!snapshot) {
            text('training-job-empty', 'Job history could not be loaded. Refresh status to try again.');
            text('training-dataset-info', 'Dataset readiness could not be loaded.');
            text('training-evaluation-empty', 'Held-out report status could not be loaded. Refresh status to try again.');
            text('training-models-empty', 'Registered models could not be loaded. Refresh status to try again.');
        }
    }
    function refreshStatus() {
        if (statusFlight || mutationPending) return statusFlight;
        stopPolling();
        statusFlight = (async () => {
            try { snapshot = await request('/api/training/status'); requestFailed = false; byId('training-error').hidden = true; render(); }
            catch (error) { showError(error, false); }
            finally { statusFlight = null; updateControls(); schedulePolling(); }
        })();
        updateControls();
        return statusFlight;
    }
    async function mutate(path, body) {
        if (mutationPending || requestFailed) return;
        mutationPending = true; stopPolling(); updateControls();
        try {
            if (statusFlight) await statusFlight;
            if (requestFailed) return;
            text('training-status', 'Waiting for the server to confirm the request…');
            const result = await request(path, body);
            snapshot.active_job = activeStates.has(result.job.status) ? result.job : null;
            snapshot.last_job = result.job;
            render();
        } catch (error) { showError(error, true); }
        finally { mutationPending = false; updateControls(); if (!requestFailed) void refreshStatus(); }
    }
    byId('training-form').addEventListener('submit', event => {
        event.preventDefault();
        if (byId('training-start').disabled || !byId('training-form').reportValidity()) return;
        const dataset = selectedDataset();
        if (!dataset?.ready) return;
        const payload = { source: dataset.source, source_file_id: dataset.file_id, timeframes: selectedTimeframes(), mode: field('mode').value, lr_schedule: field('lr_schedule').value };
        for (const name of numericFields) payload[name] = field(name).valueAsNumber;
        payload.evaluate_test = field('evaluate_test').checked;
        for (const name of cutoffFields) payload[name] = new Date(`${field(name).value}Z`).toISOString();
        if (!(payload.train_end < payload.validation_end && payload.validation_end < payload.test_end)) {
            text('training-error', 'UTC cutoffs must be chronological: training before validation, validation before testing.'); byId('training-error').hidden = false; field('validation_end').focus(); return;
        }
        byId('training-error').hidden = true;
        void mutate('/api/training/jobs', payload);
    });
    field('dataset').addEventListener('change', () => {
        datasetSelectionError = '';
        const dataset = selectedDataset();
        if (dataset) field('test_end').value = localUTC(dataset.available_through);
        renderDatasetInfo();
    });
    function updateTimeframeSelection() {
        byId('training-timeframes-error').hidden = selectedTimeframes().length > 0;
        updateControls();
    }
    byId('training-timeframes').addEventListener('change', updateTimeframeSelection);
    byId('training-select-all').addEventListener('click', () => {
        for (const input of byId('training-timeframes').querySelectorAll('input')) input.checked = true;
        updateTimeframeSelection();
    });
    byId('training-cancel').addEventListener('click', () => { const job = activeJob(); if (job && !byId('training-cancel').disabled) void mutate(`/api/training/jobs/${encodeURIComponent(job.id)}/cancel`, {}); });
    byId('training-resume').addEventListener('click', () => { const job = latestJob(); if (job && !byId('training-resume').disabled) void mutate(`/api/training/jobs/${encodeURIComponent(job.id)}/resume`, {}); });
    byId('training-refresh').addEventListener('click', refreshStatus);
    document.addEventListener('visibilitychange', () => { stopPolling(); if (!document.hidden && activeJob() && !requestFailed) void refreshStatus(); });
    void refreshStatus();
})();
