//! Inference engine for the Kronos financial time-series foundation model, on libtorch through `tch`.
//!
//! The Python package of this repository (`model/kronos.py`, `model/module.py`) is the reference:
//! every function here names the Python function it reproduces, and the parity tests in
//! `tests/parity.rs` compare both on the released checkpoints.
//!
//! Scope of this increment: one series, eval mode, optional KV cache and explicit timeframe conditioning.

pub mod calendar;
pub mod checkpoint;
pub mod checks;
pub mod chunks;
pub mod distribution;
pub mod error;
pub mod forecast;
pub mod interchange;
pub mod nn;
pub mod path_risk;
pub mod predictor;
pub mod sampling;
pub mod token_draws;
pub mod tokenizer;

#[cfg(test)]
mod test_support;

pub use checks::{AgreementReport, ForecastSummary, RepairReport};
pub use distribution::QuantileForecast;
pub use error::{Error, Result};
pub use forecast::{
    Engine, ForecastOutput, ForecastRequest, InferenceOptions, Normalization, Series,
};
pub use predictor::{Kronos, KvCache};
pub use sampling::{FixedUniforms, SamplingParams, SplitMix64, UniformSource};
pub use tokenizer::KronosTokenizer;
