/* Browser rendering uses text nodes only; reports never become executable HTML. */
(function (root) {
    'use strict';
    const stable = value => {
        if (Array.isArray(value)) return '[' + value.map(stable).join(',') + ']';
        if (value && typeof value === 'object') return '{' + Object.keys(value).sort().map(key => JSON.stringify(key) + ':' + stable(value[key])).join(',') + '}';
        return JSON.stringify(value);
    };
    function filterTrials(trials, filters) {
        return trials.filter(trial => ['timeframe', 'strategy', 'mode', 'horizon'].every(key => !filters[key] || String(trial[key]) === filters[key]));
    }
    function comparisonEvidence(trials) {
        if (trials.length < 2) return {paired: false, reason: 'Select at least two visible trials for paired comparison.'};
        if (trials.some(trial => trial.status !== 'complete')) return {paired: false, reason: 'Failed trials cannot form a paired comparison. Read their recorded errors.'};
        if (trials.some(trial => trial.timeframe !== trials[0].timeframe || trial.horizon !== trials[0].horizon)) return {paired: false, reason: 'Different timeframes or horizons: these trials are not paired comparisons.'};
        const cohort = trial => trial.folds.map(fold => [fold.fold, fold.cohort_hash || (fold.forecast_metrics || {}).pair_hash]).sort((a, b) => String(a[0]).localeCompare(String(b[0])));
        const first = cohort(trials[0]);
        if (!first.length || trials.some(trial => cohort(trial).some(row => !/^[0-9a-f]{64}$/.test(row[1] || '')))) return {paired: false, reason: 'Pairing unverified: fold-level origin/target cohort hashes are missing. Equal fold numbers alone do not prove comparable samples.'};
        if (trials.some(trial => stable(cohort(trial)) !== stable(first))) return {paired: false, reason: 'Fold cohorts differ. Do not interpret metric differences as paired evidence.'};
        const seeds = [...new Set(trials.map(trial => trial.seed))].sort((a, b) => a - b);
        return {paired: true, reason: 'Matched origin/target cohorts across ' + first.length + ' folds. Seeds: ' + seeds.join(', ') + '. This is pairing evidence, not a significance claim.'};
    }
    function trialDisposition(selection, trial) {
        if (trial.status !== 'complete') return {state: 'failed', codes: ['failed_trial']};
        const family = (selection.families || []).find(item => item.trial_ids.includes(trial.id));
        if (!family) return {state: 'unverified', codes: ['missing_family_evidence']};
        if (selection.selected_trial_ids.includes(trial.id)) return {state: 'selected', codes: []};
        if (family.eligible) return {state: 'eligible', codes: ['lower_stability_adjusted_score']};
        return {state: 'rejected', codes: [...new Set(family.rejection_reasons.map(reason => reason.split(':')[0]))]};
    }
    const api = {filterTrials, comparisonEvidence, trialDisposition};
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    root.KronosResearch = api;
    if (typeof document === 'undefined') return;

    const $ = id => document.getElementById(id);
    let report = null;
    let selected = new Set();
    let requestVersion = 0;
    const element = (tag, text, className) => {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        if (className) node.className = className;
        return node;
    };
    const display = value => value === null || value === undefined ? 'Not measured / unavailable (see evidence limitations)' : typeof value === 'number' ? String(value) : String(value);
    function evidence(value) {
        if (value === null || typeof value !== 'object') return element('span', display(value));
        if (Array.isArray(value)) {
            if (!value.length) return element('p', 'No entries recorded.', 'muted');
            const list = element('ul');
            value.forEach(item => { const row = element('li'); row.append(evidence(item)); list.append(row); });
            return list;
        }
        if (!Object.keys(value).length) return element('p', 'No evidence recorded.', 'muted');
        const list = element('dl', undefined, 'evidence');
        Object.entries(value).forEach(([key, item]) => {
            list.append(element('dt', key.replaceAll('_', ' ')));
            const entry = element('dd'); entry.append(evidence(item)); list.append(entry);
        });
        return list;
    }
    function disclosure(label, value) {
        const details = element('details');
        details.append(element('summary', label));
        details.addEventListener('toggle', () => {
            if (details.open && details.childElementCount === 1) details.append(evidence(value));
        });
        return details;
    }
    const reasonLabels = {
        insufficient_trades: 'Too few trades in a validation fold',
        insufficient_total_trades: 'Too few trades for at least one seed',
        drawdown_threshold: 'Drawdown exceeded the declared limit',
        coverage_threshold: 'Forecast interval coverage below the threshold',
        baseline_not_improved: 'Did not beat the paired baseline in every run',
        minimum_objective_threshold: 'Mean objective below the declared threshold',
        nonmatching_validation_cohorts: 'Validation samples do not match',
        missing_or_unexpected_seed_evidence: 'Seed evidence is incomplete',
        missing_or_unexpected_fold_evidence: 'Fold evidence is incomplete',
        failed_trial: 'A model or evaluation step failed',
        missing_family_evidence: 'Selection evidence is unavailable',
        lower_stability_adjusted_score: 'Passed gates; another family ranked higher',
    };
    function dispositionCell(trial) {
        const result = trialDisposition(report.selection, trial);
        const node = element('div');
        const labels = {selected: 'Selected by validation', eligible: 'Eligible, not selected', rejected: 'Rejected', failed: 'Failed', unverified: 'Unverified'};
        node.append(element('strong', labels[result.state]));
        result.codes.forEach(code => node.append(element('p', reasonLabels[code] || code.replaceAll('_', ' '), 'muted')));
        return node;
    }
    function renderSelection() {
        const selection = report.selection;
        const families = selection.families || [];
        const rows = (selection.selections || []).map(item => {
            const winner = families.find(family => family.family_hash === item.selected_family_hash);
            return [item.scope.timeframe, item.scope.horizon,
                winner ? winner.family.strategy + ' / ' + winner.family.mode : 'No eligible family',
                item.selected_trial_ids.length, item.eligible_candidate_count];
        });
        $('selection-evidence').replaceChildren(
            element('p', selection.selected_trial_ids.length + ' seed trials selected from ' + report.trials.length + ' attempted trials. Final holdout did not enter selection.'),
            scrollTable(table(['Timeframe', 'Horizon', 'Selected family', 'Seeds retained', 'Eligible families'], rows), 'Validation selection by scope'),
            disclosure('Selection thresholds, family rejection reasons and full evidence', selection),
        );
    }
    const numberFormat = new Intl.NumberFormat('en', {maximumSignificantDigits: 6});
    function shortIdentity(value) {
        const full = String(value || 'Unverified');
        const node = element('span', full.slice(0, 12));
        node.title = full;
        return node;
    }
    function table(headers, rows, caption) {
        const node = element('table');
        if (caption) node.append(element('caption', caption));
        const head = element('thead'), header = element('tr');
        headers.forEach(text => { const cell = element('th', text); cell.scope = 'col'; header.append(cell); });
        head.append(header); node.append(head);
        const body = element('tbody');
        rows.forEach(row => {
            const tr = element('tr');
            row.forEach(value => {
                const td = element('td');
                if (value instanceof Node) td.append(value);
                else if (typeof value === 'number') { td.textContent = numberFormat.format(value); td.title = String(value); }
                else td.textContent = display(value);
                tr.append(td);
            });
            body.append(tr);
        });
        node.append(body);
        return node;
    }
    function scrollTable(node, label) {
        const wrapper = element('div', undefined, 'table-scroll');
        wrapper.tabIndex = 0; wrapper.setAttribute('role', 'region'); wrapper.setAttribute('aria-label', label); wrapper.append(node);
        return wrapper;
    }
    function setStatus(message, failed = false) {
        $('load-status').textContent = message;
        $('load-status').className = 'notice' + (failed ? ' error' : '');
    }
    async function getJSON(url) {
        const response = await fetch(url, {headers: {Accept: 'application/json'}, cache: 'no-store'});
        let data;
        try { data = await response.json(); } catch (_) { throw new Error('The report service returned an unreadable response. Refresh or check the local report store.'); }
        if (!response.ok) throw new Error(data.error || 'The report service is unavailable.');
        return data;
    }
    function fillOptions(id, values, label) {
        const select = $(id); select.replaceChildren(new Option(label, ''));
        values.forEach(value => select.add(new Option(String(value), String(value))));
    }
    function filters() {
        return Object.fromEntries(['timeframe', 'strategy', 'mode', 'horizon'].map(key => [key, $(key + '-filter').value]));
    }
    function renderComparison(visible) {
        const trials = visible.filter(trial => selected.has(trial.id));
        const assessment = comparisonEvidence(trials);
        $('comparison-status').textContent = assessment.reason;
        $('comparison').replaceChildren();
        if (trials.length < 2) return;
        const rows = [];
        trials.forEach(trial => trial.folds.forEach(fold => rows.push([
            shortIdentity(trial.id), trial.mode, trial.strategy, trial.seed, fold.fold,
            shortIdentity(fold.cohort_hash || fold.forecast_metrics.pair_hash),
            fold.trading_metrics.total_return, fold.trading_metrics.max_drawdown, fold.trading_metrics.trade_count,
            disclosure('Forecast metrics', fold.forecast_metrics), disclosure('Decision reasons', fold.decision_counts),
        ])));
        const node = table(['Trial', 'Model', 'Strategy', 'Seed', 'Fold', 'Cohort', 'Return', 'Drawdown', 'Trades', 'Forecast', 'Decisions'], rows,
            (assessment.paired ? 'Paired fold evidence' : 'Unpaired evidence: descriptive only') +
            '. Returns/drawdown are fractions; displayed numbers are rounded, exact values remain in evidence.');
        node.className = 'trial-table';
        $('comparison').append(scrollTable(node, 'Selected trial fold comparison'));
        // Display each seed independently. No averaging over incomparable cohorts.
    }
    function renderTrials() {
        if (!report) return;
        const visible = filterTrials(report.trials, filters());
        selected = new Set([...selected].filter(id => visible.some(trial => trial.id === id)));
        $('trial-count').textContent = visible.length + ' of ' + report.trials.length + ' trials shown';
        const rows = visible.map(trial => {
            const label = element('label', undefined, 'compare-label');
            const checkbox = element('input'); checkbox.type = 'checkbox'; checkbox.checked = selected.has(trial.id);
            checkbox.setAttribute('aria-label', 'Compare trial ' + trial.id);
            checkbox.addEventListener('change', () => { checkbox.checked ? selected.add(trial.id) : selected.delete(trial.id); renderComparison(visible); });
            label.title = trial.id;
            label.append(checkbox, element('span', trial.id.slice(0, 12)));
            const scope = element('span', trial.timeframe + '\n' + trial.horizon + ' bars', 'cell-lines');
            const metrics = (trial.aggregate || {}).trading_metrics || {};
            return [label, dispositionCell(trial), scope, trial.strategy, trial.mode, trial.seed, trial.folds.length,
                metrics.total_return, metrics.max_drawdown, metrics.trade_count];
        });
        $('trial-table').replaceChildren();
        if (!visible.length) $('trial-table').append(element('p', 'No trials match these filters. Reset filters to see all saved trials.', 'notice'));
        else {
            const node = table(['Compare / trial', 'Validation decision and reason', 'Scope', 'Strategy', 'Model adaptation', 'Seed', 'Folds', 'Mean fold return', 'Mean fold drawdown', 'Mean fold trades'], rows,
                'Fold means are descriptive, not a continuous equity curve. Returns and drawdowns are fractions.');
            node.className = 'trial-table'; $('trial-table').append(node);
        }
        $('trial-details').replaceChildren();
        visible.forEach(trial => {
            const details = disclosure(trial.id.slice(0, 12) + ' · identity, fold, decision and GPU evidence', {
                trial_id: trial.id, parameters: trial.parameters, errors: trial.errors,
                aggregate: trial.aggregate, gpu: trial.gpu, validation_folds: trial.folds,
            });
            $('trial-details').append(details);
        });
        renderComparison(visible);
    }
    async function loadReport(id) {
        const version = ++requestVersion;
        report = null; selected.clear(); $('report-content').hidden = true; $('report-identity').textContent = '';
        if (!id) { setStatus('Select a saved report to inspect its validation and holdout evidence.'); return; }
        setStatus('Loading and verifying the selected report…');
        try {
            const data = await getJSON('/api/research/reports/' + encodeURIComponent(id));
            if (version !== requestVersion) return;
            if (!data.integrity_verified || !data.report || !Array.isArray(data.report.trials) || !data.report.selection || !data.report.holdout) throw new Error('Report response is malformed or lacks verified integrity.');
            report = data.report;
            const filterLabels = {timeframe: 'All timeframes', strategy: 'All strategies', mode: 'All model adaptations', horizon: 'All horizons'};
            Object.entries(filterLabels).forEach(([key, label]) => {
                const values = [...new Set(report.trials.map(trial => trial[key]))].sort((a, b) => typeof a === 'number' ? a - b : a.localeCompare(b));
                fillOptions(key + '-filter', values, label);
            });
            $('report-identity').textContent = report.study_id + ' · ' + report.created_at + ' · ' + report.status + ' · report hash ' + report.report_hash;
            renderSelection();
            $('holdout-evidence').replaceChildren(
                element('p', 'Final holdout: ' + report.holdout.status + '. ' + report.holdout.results.length + ' selected seed results.'),
                disclosure('Held-out metrics and baseline evidence', report.holdout),
            );
            $('limitations').replaceChildren(evidence(report.limitations));
            $('manifest').replaceChildren(disclosure('Source declarations and data quality evidence', report.data_manifest));
            $('report-content').hidden = false;
            renderTrials();
            setStatus('Verified saved report loaded. ' + (report.status === 'incomplete' ? 'This study is incomplete; review failed trials and limitations.' : 'Review data limitations before comparing outcomes.'));
        } catch (error) {
            if (version !== requestVersion) return;
            report = null; $('report-content').hidden = true;
            setStatus(error.message + ' Refresh reports to retry; no previous result is being shown.', true);
        }
    }
    async function loadReports() {
        const version = ++requestVersion;
        const previous = $('report-filter').value;
        report = null; selected.clear(); $('report-content').hidden = true; $('report-identity').textContent = '';
        $('refresh').disabled = true; $('report-filter').disabled = true;
        $('report-filter').replaceChildren(new Option('Loading reports…', ''));
        setStatus('Loading verified report metadata…');
        try {
            const data = await getJSON('/api/research/reports');
            if (version !== requestVersion) return;
            if (!Array.isArray(data.reports)) throw new Error('Report listing is malformed.');
            $('report-filter').replaceChildren(new Option(data.reports.length ? 'Select a saved report' : 'No saved reports', ''));
            data.reports.forEach(item => $('report-filter').add(new Option(item.study_id + ' · ' + item.created_at + ' · ' + item.status + ' · ' + item.report_hash.slice(0, 8), item.report_hash)));
            $('report-filter').disabled = !data.reports.length;
            if (!data.reports.length) setStatus('No saved research reports in the configured directory. Generate an authorized local research report with the CLI, then refresh. This page cannot start a run.');
            else {
                setStatus(data.reports.length + ' verified reports available. Select one to inspect its evidence.');
                if (data.reports.some(item => item.report_hash === previous)) { $('report-filter').value = previous; await loadReport(previous); }
            }
        } catch (error) {
            if (version !== requestVersion) return;
            $('report-filter').replaceChildren(new Option('Reports unavailable', ''));
            setStatus(error.message + ' Check the local report configuration or integrity, then refresh.', true);
        } finally { $('refresh').disabled = false; }
    }
    $('refresh').addEventListener('click', loadReports);
    $('report-filter').addEventListener('change', event => loadReport(event.target.value));
    ['timeframe', 'strategy', 'mode', 'horizon'].forEach(key => $(key + '-filter').addEventListener('change', renderTrials));
    $('clear-filters').addEventListener('click', () => { ['timeframe', 'strategy', 'mode', 'horizon'].forEach(key => { $(key + '-filter').value = ''; }); selected.clear(); renderTrials(); });
    loadReports();
})(typeof globalThis !== 'undefined' ? globalThis : this);
