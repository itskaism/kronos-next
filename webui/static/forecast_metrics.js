/* Pure exact-cohort metrics shared by the browser and behavioral tests. */
(function (root) {
    'use strict';
    function getPredictionQuality(predictions, actuals) {
        if (!Array.isArray(predictions) || !Array.isArray(actuals) || !predictions.length ||
            predictions.length !== actuals.length ||
            predictions.some((pred, i) => pred.timestamp !== actuals[i].timestamp)) return null;
        const count = predictions.length;
        let mae = 0, rmse = 0, mape = 0;
        let zeroActual = false, percentageOverflow = false;
        const unavailable = reason => ({mae: null, rmse: null, mape: null,
            reasons: {mae: reason, rmse: reason, mape: reason}});
        for (let i = 0; i < count; i++) {
            const predicted = predictions[i].close, actual = actuals[i].close;
            if (!Number.isFinite(predicted) || !Number.isFinite(actual)) {
                return unavailable('invalid_input');
            }
            const error = Math.abs(predicted - actual);
            if (!Number.isFinite(error)) return unavailable('overflow');
            // Divide before accumulation and use hypot rather than squaring prices.
            mae += error / count;
            rmse = Math.hypot(rmse, error / Math.sqrt(count));
            if (actual === 0) {
                zeroActual = true;
            } else {
                const percentage = (error / Math.abs(actual)) * 100;
                if (!Number.isFinite(percentage)) percentageOverflow = true;
                else mape += percentage / count;
            }
        }
        percentageOverflow ||= !Number.isFinite(mape);
        const percentageReason = zeroActual && percentageOverflow ? 'zero_actual_and_overflow' :
            zeroActual ? 'zero_actual' : percentageOverflow ? 'overflow' : null;
        return {
            mae: Number.isFinite(mae) ? mae : null,
            rmse: Number.isFinite(rmse) ? rmse : null,
            mape: percentageReason === null ? mape : null,
            reasons: {mae: Number.isFinite(mae) ? null : 'overflow',
                rmse: Number.isFinite(rmse) ? null : 'overflow', mape: percentageReason},
        };
    }
    function formatForecastMetric(value, digits, reason) {
        if (Number.isFinite(value)) return value.toFixed(digits);
        const labels = {zero_actual: 'Undefined (zero actual)', overflow: 'Unavailable (overflow)',
            zero_actual_and_overflow: 'Undefined (zero actual and overflow)', invalid_input: 'Unavailable (invalid input)'};
        return labels[reason] || 'Unavailable';
    }
    root.getPredictionQuality = getPredictionQuality;
    root.formatForecastMetric = formatForecastMetric;
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {getPredictionQuality, formatForecastMetric};
    }
})(globalThis);
