"""A forecast is never shown under another dataset than the one it was asked for.

Seen as a review comment on the fork pull request bhasinvansh05/Kronos #3 ("stale requests overwrite the
chart"); this page had the same shape.  The page's own
``startPrediction`` and ``loadData`` are taken from webui/templates/index.html and run under Node.js with a
made-up ``document`` and ``axios``: a forecast of a.csv is on its way, the dataset changes, and the answer
for a.csv arrives last.  Two guards are tested: loading is held back while a forecast runs, and an answer is
dropped when the page holds another dataset by any other way.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "webui" / "templates" / "index.html"

SCRIPT = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
const mode = process.argv[2];
function extract(name) {
  const start = html.indexOf('async function ' + name + '(');
  if (start < 0) throw new Error('no function ' + name);
  let depth = 0;
  for (let j = html.indexOf('{', start); j < html.length; j++) {
    if (html[j] === '{') depth++;
    else if (html[j] === '}' && --depth === 0) return html.slice(start, j + 1);
  }
}
const shown = [], said = [], pending = [];
let currentDataFile = 'a.csv', currentDataInfo = {};
let sliderData = {lookback: 4, windowSize: 7, totalRows: 100, startDate: new Date(0), endDate: new Date(1e9)};
let modelLoading = false, predictionBusy = false, selectedModelKey = 'k', loadedModelKey = 'k';
const element = () => ({style: {left: '0%'}, value: '4', textContent: '', disabled: false});
let selectedFile = 'a.csv';
const document = {getElementById: id => id === 'data-file-select' ? {value: selectedFile} : element()};
const axios = {post: (url, body) => new Promise((resolve, reject) => pending.push({url, body, resolve, reject}))};
function showLoading() {} function updatePredictionAvailability() {}
function showStatus(kind, message) { said.push([kind, currentDataFile, String(message)]); }
function clearSelectedData() { currentDataFile = null; currentDataInfo = null; sliderData = null; }
function showDataInfo() { sliderData = {lookback: 4, windowSize: 7, totalRows: 100, startDate: new Date(0), endDate: new Date(1e9)}; }
function isLatestForecast() { return true; }
function displayPredictionResult() { shown.push(currentDataFile); }
const console = {log() {}, error() {}};
eval(extract('startPrediction'));
eval(extract('loadData'));
const turn = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  const prediction = startPrediction();          // a forecast of a.csv is on its way
  await turn();
  let loadRequests = 0;
  if (mode.startsWith('changed-elsewhere')) {
    currentDataFile = 'b.csv';                    // the page holds another dataset by a way that is not loadData
  } else if (mode !== 'undisturbed') {
    selectedFile = 'b.csv';
    const load = loadData();                      // meanwhile the user loads b.csv
    await turn();
    const loading = pending.find(x => x.url === '/api/load-data');
    if (loading) { loadRequests++; loading.resolve({data: {success: true, data_info: {}, message: 'loaded'}}); }
    await load;
  }
  const forecast = pending.find(x => x.url === '/api/predict');
  if (mode.endsWith('failed')) forecast.reject(new Error('the server said no'));
  else forecast.resolve({data: {success: true, chart: '{}', message: 'forecast ready'}});
  await prediction;
  process.stdout.write(JSON.stringify({requested_for: forecast.body.file_path, shown_while_the_page_holds: shown,
                                       said, holds: currentDataFile, busy: predictionBusy, loadRequests}));
})();
"""


def play(mode: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to run the page's own functions")
    done = subprocess.run([node, "-e", SCRIPT, str(PAGE), mode], capture_output=True, text=True, timeout=20)
    assert done.returncode == 0, done.stderr[-600:]
    return json.loads(done.stdout)


def test_a_forecast_is_never_shown_under_another_dataset():
    result = play("answer-arrives-last")
    assert result["requested_for"] == "a.csv"
    # Either the load was held back (the page still holds a.csv) or the late answer was dropped (nothing shown).
    assert all(holds == "a.csv" for holds in result["shown_while_the_page_holds"]), result
    assert result["busy"] is False


def test_loading_another_dataset_is_held_back_while_a_forecast_runs():
    result = play("answer-arrives-last")
    assert result["loadRequests"] == 0 and result["holds"] == "a.csv", result
    assert result["shown_while_the_page_holds"] == ["a.csv"]
    assert any(kind == "error" and "forecast is running" in message.lower() for kind, _, message in result["said"]), result


def test_a_failure_of_the_old_request_is_not_reported_under_another_dataset():
    for mode in ("failed", "changed-elsewhere-failed"):
        result = play(mode)
        assert not [line for line in result["said"] if line[1] == "b.csv" and "Prediction failed" in line[2]], result
        assert result["busy"] is False


def test_an_answer_is_dropped_when_the_page_holds_another_dataset_by_any_other_way():
    result = play("changed-elsewhere")
    assert result["shown_while_the_page_holds"] == [] and result["holds"] == "b.csv", result
    assert not [line for line in result["said"] if line[0] == "success"], result
    assert result["busy"] is False


def test_an_undisturbed_forecast_is_shown_under_its_own_dataset():
    result = play("undisturbed")
    assert result["shown_while_the_page_holds"] == ["a.csv"] and result["holds"] == "a.csv"
    assert ["success", "a.csv", "forecast ready"] in result["said"]


def test_a_failure_of_an_undisturbed_forecast_is_reported():
    result = play("undisturbed-failed")
    assert ["error", "a.csv", "Prediction failed: the server said no"] in result["said"]
