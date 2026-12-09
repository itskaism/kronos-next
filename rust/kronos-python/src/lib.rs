use kronos_engine::interchange::{forecast_batch, parse_request, MAX_RESPONSE_BYTES};
use kronos_engine::Engine;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::Mutex;
use tch::Device;

#[pyclass(frozen, module = "_kronos_native")]
struct NativeEngine(Mutex<Engine>);

#[pymethods]
impl NativeEngine {
    #[new]
    #[pyo3(signature=(model_dir, tokenizer_dir, *, device="cpu", max_context=512, clip=5.0))]
    fn new(
        py: Python<'_>,
        model_dir: PathBuf,
        tokenizer_dir: PathBuf,
        device: &str,
        max_context: i64,
        clip: f32,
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
            let mut engine = Engine::load(&model_dir, &tokenizer_dir, device)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            engine.max_context = max_context;
            engine.clip = clip;
            Ok(Self(Mutex::new(engine)))
        })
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

#[pymodule]
fn _kronos_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeEngine>()
}
