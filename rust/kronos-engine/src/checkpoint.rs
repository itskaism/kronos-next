//! Strict loading of a checkpoint folder holding `config.json` and `model.safetensors`.
//!
//! Like the Python loaders in this repository, a checkpoint loads only when its tensor names and shapes
//! are exactly those the model needs: a missing, extra or misshapen tensor is an error.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Deserialize;
use tch::{Device, Kind, Tensor};

use crate::error::{Error, Result};

#[cfg(test)]
mod archive_tests {
    use tch::Tensor;

    #[test]
    fn npz_is_disabled_and_safetensors_still_loads() {
        let root = std::env::temp_dir().join(format!("kronos-archive-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let archive = root.join("input.npz");
        std::fs::write(&archive, b"PK\x05\x06\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0").unwrap();
        assert!(Tensor::read_npz(&archive)
            .unwrap_err()
            .to_string()
            .contains("disabled"));
        let tensor = Tensor::from_slice(&[1.0f32, 2.0]);
        let output = root.join("output.npz");
        assert!(Tensor::write_npz(&[("value", &tensor)], &output)
            .unwrap_err()
            .to_string()
            .contains("disabled"));
        assert_eq!(std::fs::metadata(&output).unwrap().len(), 0);
        Tensor::write_safetensors(&[("value", &tensor)], root.join("model.safetensors")).unwrap();
        let loaded = Tensor::read_safetensors(root.join("model.safetensors")).unwrap();
        assert!(loaded[0].1.equal(&tensor));
        std::fs::remove_dir_all(root).unwrap();
    }
}

/// Settings of `KronosTokenizer` read from its `config.json`; training-only settings are ignored.
#[derive(Clone, Debug, Deserialize)]
pub struct TokenizerConfig {
    pub d_in: i64,
    pub d_model: i64,
    pub n_heads: i64,
    pub ff_dim: i64,
    pub n_enc_layers: i64,
    pub n_dec_layers: i64,
    pub s1_bits: i64,
    pub s2_bits: i64,
    pub group_size: i64,
}

/// Settings of `Kronos` read from its `config.json`; dropout settings are ignored (eval mode).
#[derive(Clone, Debug, Deserialize)]
pub struct PredictorConfig {
    pub s1_bits: i64,
    pub s2_bits: i64,
    pub n_layers: i64,
    pub d_model: i64,
    pub n_heads: i64,
    pub ff_dim: i64,
    pub learn_te: bool,
    #[serde(default)]
    pub timeframes: Vec<String>,
}

/// Tensors of one `model.safetensors`, handed out by name and checked for shape and dtype.
pub struct Weights {
    path: PathBuf,
    tensors: BTreeMap<String, Tensor>,
    device: Device,
}

/// Reads `config.json` of a checkpoint folder.
pub fn read_config<T: DeserializeOwned>(dir: &Path) -> Result<T> {
    read_config_observed(dir, &mut |_, _| {})
}

pub(crate) fn read_config_observed<T: DeserializeOwned>(
    dir: &Path,
    observe: &mut dyn FnMut(&str, &[u8]),
) -> Result<T> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|source| Error::Io {
        path: path.clone(),
        source,
    })?;
    observe("config.json", &bytes);
    serde_json::from_slice(&bytes).map_err(|source| Error::Config { path, source })
}

impl Weights {
    /// Reads `model.safetensors` of a checkpoint folder; tensors move to `device` when taken.
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        Self::open_observed(dir, device, &mut |_, _| {})
    }

    pub(crate) fn open_observed(
        dir: &Path,
        device: Device,
        observe: &mut dyn FnMut(&str, &[u8]),
    ) -> Result<Self> {
        let path = dir.join("model.safetensors");
        if !path.is_file() {
            return Err(Error::Checkpoint {
                path,
                message: "model.safetensors not found".into(),
            });
        }
        let bytes = std::fs::read(&path).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        let archive =
            safetensors::SafeTensors::deserialize(&bytes).map_err(|e| Error::Checkpoint {
                path: path.clone(),
                message: e.to_string(),
            })?;
        observe("model.safetensors", &bytes);
        let tensors = archive
            .tensors()
            .into_iter()
            .map(|(name, view)| Ok((name, Tensor::try_from(view)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            path,
            tensors,
            device,
        })
    }

    fn error<T>(&self, message: String) -> Result<T> {
        Err(Error::Checkpoint {
            path: self.path.clone(),
            message,
        })
    }

    /// Removes the tensor `name`, checks its shape and dtype and moves it to the device.
    pub fn take_kind(&mut self, name: &str, shape: &[i64], kind: Kind) -> Result<Tensor> {
        let Some(tensor) = self.tensors.remove(name) else {
            return self.error(format!("missing tensor {name}"));
        };
        if tensor.size() != shape || tensor.kind() != kind {
            return self.error(format!(
                "tensor {name} is {:?} {:?}, expected {shape:?} {kind:?}",
                tensor.size(),
                tensor.kind()
            ));
        }
        Ok(tensor.to_device(self.device))
    }

    /// Removes the float32 tensor `name`.
    pub fn take(&mut self, name: &str, shape: &[i64]) -> Result<Tensor> {
        self.take_kind(name, shape, Kind::Float)
    }

    /// Fails when tensors that the model does not use are left over.
    pub fn finish(self) -> Result<()> {
        if self.tensors.is_empty() {
            return Ok(());
        }
        let left: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        self.error(format!("unexpected tensors: {}", left.join(", ")))
    }
}
