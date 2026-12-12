use kronos_engine::checks::{agreement_report, repair_report, summarize_forecast};
use kronos_engine::interchange::{forecast_batch, parse_request, MAX_RESPONSE_BYTES};
use kronos_engine::Engine;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Mutex;
use tch::Device;

#[pyclass(frozen, module = "_kronos_native")]
struct NativeEngine(Mutex<Engine>, Option<String>);

#[pymethods]
impl NativeEngine {
    #[new]
    #[pyo3(signature=(model_dir, tokenizer_dir, *, device="cpu", max_context=512, clip=5.0, evidence=false))]
    fn new(
        py: Python<'_>,
        model_dir: PathBuf,
        tokenizer_dir: PathBuf,
        device: &str,
        max_context: i64,
        clip: f32,
        evidence: bool,
    ) -> PyResult<Self> {
        let device = match device {
            "cpu" => Device::Cpu,
            "cuda" if tch::Cuda::is_available() => Device::Cuda(0),
            "cuda" => return Err(PyValueError::new_err("CUDA is unavailable")),
            _ => return Err(PyValueError::new_err("device must be cpu or cuda")),
        };
        if max_context <= 0 || !clip.is_finite() || clip <= 0.0 {
            return Err(PyValueError::new_err(
                "max_context and clip must be positive and finite",
            ));
        }
        py.detach(move || {
            let mut files = serde_json::json!({});
            let mut engine =
                Engine::load_observed(&model_dir, &tokenizer_dir, device, |role, file, bytes| {
                    if evidence {
                        use std::fmt::Write;
                        let mut hash = String::with_capacity(64);
                        for byte in Sha256::digest(bytes) {
                            write!(hash, "{byte:02x}").expect("writing to a String cannot fail");
                        }
                        files[role][file] = hash.into();
                    }
                })
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            engine.max_context = max_context;
            engine.clip = clip;
            let identity = evidence.then(|| {
                serde_json::json!({"files":files, "clip":clip, "max_context":max_context,
                "supported_timeframes":engine.model.config.timeframes, "device":if device==Device::Cpu {"cpu"} else {"cuda"}})
                .to_string()
            });
            Ok(Self(Mutex::new(engine), identity))
        })
    }

    #[getter]
    fn evidence_json(&self) -> Option<&str> {
        self.1.as_deref()
    }

    fn forecast_json(&self, py: Python<'_>, payload: &[u8]) -> PyResult<String> {
        py.detach(|| {
            let request =
                parse_request(payload).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let results = {
                let engine = self.0.lock().map_err(|_| {
                    PyRuntimeError::new_err("native engine failed; construct a new engine")
                })?;
                forecast_batch(&engine, &request)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
            };
            let output = serde_json::to_string(&results)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if output.len() > MAX_RESPONSE_BYTES {
                return Err(PyValueError::new_err("JSON response exceeds 128 MiB"));
            }
            Ok(output)
        })
    }
}

fn check_response_size(output: String) -> PyResult<String> {
    if output.len() > MAX_RESPONSE_BYTES {
        return Err(PyValueError::new_err("JSON response exceeds 128 MiB"));
    }
    Ok(output)
}

#[pyfunction]
fn repair_report_json(
    py: Python<'_>,
    raw_paths: Vec<f64>,
    shape: (usize, usize, usize),
) -> PyResult<String> {
    py.detach(move || {
        let report = repair_report(&raw_paths, [shape.0, shape.1, shape.2, 6])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&report)
            .map_err(|e| PyValueError::new_err(e.to_string()))
            .and_then(check_response_size)
    })
}

#[pyfunction]
fn agreement_report_json(
    py: Python<'_>,
    series_paths: Vec<f64>,
    shape: (usize, usize),
    context_close: Vec<f64>,
) -> PyResult<String> {
    py.detach(move || {
        let report = agreement_report(&series_paths, shape.0, shape.1, &context_close)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&report)
            .map_err(|e| PyValueError::new_err(e.to_string()))
            .and_then(check_response_size)
    })
}

#[pyfunction]
fn summarize_forecast_json(
    py: Python<'_>,
    raw_paths: Vec<f64>,
    repaired_paths: Vec<f64>,
    shape: (usize, usize, usize),
) -> PyResult<String> {
    py.detach(move || {
        let summary =
            summarize_forecast(&raw_paths, &repaired_paths, [shape.0, shape.1, shape.2, 6])
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&summary)
            .map_err(|e| PyValueError::new_err(e.to_string()))
            .and_then(check_response_size)
    })
}

#[pymodule]
fn _kronos_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeEngine>()?;
    module.add_function(wrap_pyfunction!(repair_report_json, module)?)?;
    module.add_function(wrap_pyfunction!(agreement_report_json, module)?)?;
    module.add_function(wrap_pyfunction!(summarize_forecast_json, module)?)?;
    Ok(())
}
