//! A draw stream belongs to one request/chunk; it never seeds a global torch generator.
use crate::error::{Error, Result};
use crate::sampling::{draw, uniform_tensor, SplitMix64, UniformSource};
use serde::{Deserialize, Serialize};
use std::{
    ffi::{c_char, c_int, c_void, CStr},
    ptr::NonNull,
};
use tch::{Device, Tensor};

extern "C" {
    fn kronos_generator_new(
        device: c_int,
        seed: u64,
        error: *mut c_char,
        size: usize,
    ) -> *mut c_void;
    fn kronos_generator_free(ptr: *mut c_void);
    fn kronos_multinomial(
        ptr: *mut c_void,
        probs: *const c_void,
        out: *mut c_void,
        error: *mut c_char,
        size: usize,
    ) -> bool;
}
struct PrivateGenerator(NonNull<c_void>);
impl Drop for PrivateGenerator {
    fn drop(&mut self) {
        unsafe { kronos_generator_free(self.0.as_ptr()) };
    }
}
fn native_error(error: &[c_char]) -> Error {
    // The zero-initialized array remains NUL terminated even if snprintf truncates the exception.
    Error::Request(
        unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_string_lossy()
            .into_owned(),
    )
}
enum Method {
    Uniforms(Tensor),
    Torch(PrivateGenerator),
}
pub struct Draws(Method);
impl Draws {
    pub(crate) fn next(&mut self, probs: &Tensor, step: i64, head: i64) -> Result<Tensor> {
        match &mut self.0 {
            Method::Uniforms(u) => Ok(draw(probs, &u.get(step).get(head))),
            Method::Torch(gen) => {
                let mut out = Tensor::new();
                let mut error = [0; 512];
                // tch's pointers are live at::Tensor objects. The C++ call assigns the owned output
                // tensor and borrows probs only for this call; it cannot unwind through the ABI.
                let ok = unsafe {
                    kronos_multinomial(
                        gen.0.as_ptr(),
                        probs.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                if ok {
                    Ok(out)
                } else {
                    Err(native_error(&error))
                }
            }
        }
    }
}
pub trait TokenSource {
    fn prepare(&mut self, horizon: i64, n: i64, device: Device) -> Result<Draws>;
}
impl<T: UniformSource + ?Sized> TokenSource for T {
    fn prepare(&mut self, horizon: i64, n: i64, device: Device) -> Result<Draws> {
        Ok(Draws(Method::Uniforms(uniform_tensor(
            self,
            &[horizon, 2, n],
            device,
        )?)))
    }
}
#[derive(Default, Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneratorKind {
    #[default]
    NativeSplitmix64InverseCdf,
    TorchMultinomial,
}
#[derive(Clone, Copy)]
pub struct Seeded(pub GeneratorKind, pub u64);
impl From<u64> for Seeded {
    fn from(seed: u64) -> Self {
        Self(GeneratorKind::default(), seed)
    }
}
impl TokenSource for Seeded {
    fn prepare(&mut self, h: i64, n: i64, device: Device) -> Result<Draws> {
        match self.0 {
            GeneratorKind::NativeSplitmix64InverseCdf => {
                SplitMix64::new(self.1).prepare(h, n, device)
            }
            GeneratorKind::TorchMultinomial => {
                let index = match device {
                    Device::Cpu => -1,
                    Device::Cuda(i) => i
                        .try_into()
                        .map_err(|_| Error::Request("invalid CUDA index".into()))?,
                    _ => {
                        return Err(Error::Request(
                            "torch multinomial supports CPU and CUDA".into(),
                        ))
                    }
                };
                let mut error = [0; 512];
                let ptr =
                    unsafe { kronos_generator_new(index, self.1, error.as_mut_ptr(), error.len()) };
                Ok(Draws(Method::Torch(PrivateGenerator(
                    NonNull::new(ptr).ok_or_else(|| native_error(&error))?,
                ))))
            }
        }
    }
}
