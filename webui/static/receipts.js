(() => {
    'use strict';
    const el = id => document.getElementById(id);
    let selected = null;
    let detailRequest = 0;
    let targetPage = 0;
    const targetsPerPage = 50;
    const chartHeight = 420;
    let chartState = null;
    let chartVersion = 0, appliedChartVersion = 0;
    let chartRunning = false, chartNeedsPurge = false, chartWidth = 0;
    const number = value => Number.isFinite(value) ? Number(value).toPrecision(7) : 'Unavailable';
    const text = (tag, value) => { const node = document.createElement(tag); node.textContent = value; return node; };
    async function get(url) {
        const response = await fetch(url, {credentials: 'same-origin'});
        const body = await response.json();
        return {ok: response.ok, body};
    }
    function options(id, count, prefix) {
        el(id).replaceChildren(...Array.from({length: count}, (_, i) => {
            const option = text('option', `${prefix} ${i + 1}`); option.value = i; return option;
        }));
    }
    function requestChart(state) {
        chartState = state;
        chartVersion++;
        if (!state) chartNeedsPurge = true;
        el('receipt-chart').hidden = !state;
        el('receipt-chart-title').hidden = !state;
        void flushChart();
    }
    async function flushChart() {
        if (chartRunning || !window.Plotly) return;
        chartRunning = true;
        try {
            while (appliedChartVersion !== chartVersion) {
                const version = chartVersion, state = chartState;
                const host = el('receipt-chart');
                try {
                    // Never purge or resize a graph while its previous react is pending.
                    if (chartNeedsPurge) {
                        Plotly.purge(host);
                        host.replaceChildren();
                        chartNeedsPurge = false;
                    }
                    if (state) {
                        host.hidden = false;
                        chartWidth = host.clientWidth;
                        if (chartWidth > 0) {
                            await Plotly.react(host, state.data,
                                {...state.layout, width: chartWidth, height: chartHeight, autosize: false},
                                {responsive: false, displaylogo: false});
                        }
                    } else {
                        host.hidden = true;
                    }
                } catch (error) {
                    if (version === chartVersion) {
                        el('receipt-status').textContent = `Chart could not be rendered: ${error.message}. Forecast values remain available in the table.`;
                    }
                }
                appliedChartVersion = version;
            }
        } finally {
            chartRunning = false;
        }
    }
    function resizeChart() {
        const width = el('receipt-chart').clientWidth;
        if (chartState && width > 0 && width !== chartWidth) requestChart(chartState);
    }

    function renderPaths(updateChart = true) {
        if (!selected?.forecast) return;
        const batch = Number(el('receipt-batch').value);
        const sample = Number(el('receipt-sample').value);
        const kind = el('receipt-kind').value;
        const forecast = selected.forecast;
        const summary = selected.summary[kind];
        const timestamps = forecast.timestamps[batch];
        const paths = forecast[`${kind}_paths`][batch];
        const columns = forecast.columns;
        el('receipt-summary').textContent = `${paths.length} samples × ${timestamps.length} targets. ${kind} values. Quantiles: uncalibrated. Changed values across all paths: ${selected.summary.changed_values}.`;
        const heading = document.createElement('tr');
        for (const label of ['Timestamp', 'Summary', ...columns]) {
            const th = text('th', label); th.scope = 'col'; heading.append(th);
        }
        el('receipt-table-head').replaceChildren(heading);
        const rows = document.createDocumentFragment();
        const start = targetPage * targetsPerPage;
        const end = Math.min(start + targetsPerPage, timestamps.length);
        el('receipt-page').textContent = `Targets ${start + 1}–${end} of ${timestamps.length}`;
        el('receipt-prev').disabled = start === 0;
        el('receipt-next').disabled = end === timestamps.length;
        timestamps.slice(start, end).forEach((timestamp, offset) => {
            const i = start + offset;
            const variants = [
                ['Mean', summary.mean[batch][i]],
                ['q0.1 (uncalibrated)', summary.quantiles['0.1'][batch][i]],
                ['q0.5 (uncalibrated)', summary.quantiles['0.5'][batch][i]],
                ['q0.9 (uncalibrated)', summary.quantiles['0.9'][batch][i]],
                [`Sample ${sample + 1}`, paths[sample][i]],
            ];
            for (const [label, values] of variants) {
                const row = document.createElement('tr');
                row.append(text('td', timestamp), text('td', label));
                values.forEach(value => row.append(text('td', number(value))));
                rows.append(row);
            }
        });
        el('receipt-table-body').replaceChildren(rows);
        if (window.Plotly && updateChart) {
            const close = values => values[batch].map(row => row[3]);
            requestChart({data: [
                {x: timestamps, y: close(summary.quantiles['0.1']), name: 'q0.1 uncalibrated', mode: 'lines', line: {color: '#4a5568', dash: 'dot'}},
                {x: timestamps, y: close(summary.quantiles['0.9']), name: 'q0.9 uncalibrated', mode: 'lines', line: {color: '#4a5568', dash: 'dash'}},
                {x: timestamps, y: close(summary.mean), name: `${kind} mean close`, mode: 'lines', line: {color: '#234e52'}},
                {x: timestamps, y: paths[sample].map(row => row[3]), name: `Sample ${sample + 1}`, mode: 'lines', line: {color: '#9b2c2c'}},
            ], layout: {title: {text: ''},
                margin: {l: 65, r: 20, t: 110, b: 75},
                legend: {orientation: 'h', x: 0, xanchor: 'left', y: 1.04, yanchor: 'bottom'},
                xaxis: {title: {text: 'Target timestamp', standoff: 12}, automargin: true},
                yaxis: {title: {text: 'Close price', standoff: 12}, automargin: true},
                template: 'plotly_white'}});
        }
    }
    function show(view) {
        selected = view;
        el('receipt-detail').hidden = false;
        el('receipt-title').textContent = view.receipt_id ? `Receipt ${view.receipt_id}` : 'Receipt unavailable';
        el('receipt-state').textContent = `State: ${(view.states || [view.state]).join(', ')}. ${view.persisted ? 'Persisted.' : 'Not persisted.'} ${view.authority || 'Forecast evidence only; no trading authority.'}`;
        el('receipt-issues').replaceChildren(...(view.quality_issues || []).map(issue => text('li', issue)));
        el('receipt-identities').textContent = JSON.stringify({receipt_sha256: view.receipt_id || null,
            forecast_sha256: view.forecast_sha256 || null, created_at: view.created_at || null,
            provenance: view.provenance, model_metadata: view.metadata || view.forecast?.metadata,
            analytics: view.summary?.analytics, stale_after_seconds: view.stale_after_seconds}, null, 2);
        el('receipt-actuals').textContent = JSON.stringify({analysis: view.analysis || {state: 'unavailable'}, observations: view.actual_data || []}, null, 2);
        if (!view.forecast) {
            el('receipt-table-body').replaceChildren(); el('receipt-table-head').replaceChildren();
            el('receipt-summary').textContent = 'No valid forecast values available.';
            requestChart(null);
            for (const id of ['receipt-batch', 'receipt-sample']) el(id).replaceChildren();
            el('receipt-page').textContent = '';
            el('receipt-prev').disabled = true;
            el('receipt-next').disabled = true;
            return;
        }
        targetPage = 0;
        options('receipt-batch', view.summary.shape[0], 'Batch');
        options('receipt-sample', view.summary.shape[1], 'Sample');
        renderPaths();
    }
    async function openReceipt(id) {
        const request = ++detailRequest;
        el('receipt-status').textContent = 'Loading and validating saved receipt…';
        try {
            const {body} = await get(`/api/forecast-receipts/${encodeURIComponent(id)}`);
            if (request !== detailRequest) return;
            show(body);
            el('receipt-status').textContent = body.forecast ? 'Saved receipt loaded; this is a replay, not a new forecast.' : `Receipt ${body.state}.`;
        } catch (error) {
            if (request !== detailRequest) return;
            selected = null; el('receipt-detail').hidden = true;
            requestChart(null);
            el('receipt-status').textContent = `Receipt could not be loaded: ${error.message}. Refresh to retry.`;
        }
    }
    async function refresh() {
        el('receipt-status').textContent = 'Loading saved receipts…';
        try {
            const {ok, body} = await get('/api/forecast-receipts');
            el('receipt-list').replaceChildren();
            for (const id of ['receipt-left', 'receipt-right']) {
                const option = text('option', 'Choose receipt'); option.value = ''; el(id).replaceChildren(option);
            }
            for (const item of body.items || []) {
                const row = document.createElement('li');
                const button = text('button', `Open ${item.receipt_id.slice(0, 16)}…`); button.type = 'button';
                button.addEventListener('click', () => openReceipt(item.receipt_id));
                row.append(button, text('p', `${(item.states || [item.state]).join(', ')} · ${item.created_at || 'Creation time unavailable'}`));
                if (item.quality_issues?.length) row.append(text('p', item.quality_issues.join('; ')));
                el('receipt-list').append(row);
                if (item.state !== 'invalid') for (const id of ['receipt-left', 'receipt-right']) {
                    const option = text('option', `${item.receipt_id.slice(0, 16)}… · ${item.created_at}`);
                    option.value = item.receipt_id; el(id).append(option);
                }
            }
            el('receipt-status').textContent = !ok ? `Receipt store invalid: ${(body.quality_issues || []).join('; ')}` :
                body.truncated ? `Partial listing: ${body.quality_issues.join('; ')}` :
                body.items.length ? `${body.items.length} saved receipts. Open a receipt to inspect raw and repaired paths.` :
                'Missing: no saved receipts. Forecasting does not save by default; the local operator must enable KRONOS_SAVE_PREDICTIONS.';
        } catch (error) { el('receipt-status').textContent = `Receipt listing failed: ${error.message}. Refresh to retry.`; }
    }
    async function compare() {
        const target = el('receipt-comparison'); target.hidden = false;
        const left = el('receipt-left').value, right = el('receipt-right').value;
        if (!left || !right) { target.textContent = 'Choose two saved receipts before comparing.'; return; }
        target.textContent = 'Checking exact origin, data, instrument, calendar and target cohorts…';
        try {
            const {body} = await get(`/api/forecast-receipts/compare?${new URLSearchParams({left, right})}`);
            target.textContent = JSON.stringify(body, null, 2);
        } catch (error) { target.textContent = `Comparison failed: ${error.message}. Try again.`; }
    }
    window.showLiveForecast = result => {
        ++detailRequest;
        show(result);
        if (result.persisted) refresh();
    };
    el('receipt-refresh').addEventListener('click', refresh);
    el('receipt-compare').addEventListener('click', compare);
    el('receipt-prev').addEventListener('click', () => { targetPage--; renderPaths(false); });
    el('receipt-next').addEventListener('click', () => { targetPage++; renderPaths(false); });
    for (const id of ['receipt-batch', 'receipt-kind', 'receipt-sample']) el(id).addEventListener('change', () => { targetPage = 0; renderPaths(); });
    if (window.ResizeObserver) {
        new ResizeObserver(resizeChart).observe(el('receipt-chart'));
    } else {
        window.addEventListener('resize', resizeChart);
    }
    refresh();
})();
