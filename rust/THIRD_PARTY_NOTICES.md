# Third-party notices for `rust/`

## rusty_kronos

- Source: https://github.com/ian-p-johnson/rusty_kronos, commit
  `dccf701866ba5ea76a23b1356be1d5d25bd7dd3f` (2026-10-15), a Rust port of Kronos on `tch` by
  Ian Johnson.
- Licence: MIT. The repository's `LICENSE` file carries the copyright notice reproduced below.
- Adapted here: the link step of `kronos-engine/build.rs` and `kronos-cli/build.rs` (keeping
  `libtorch_cuda` linked with `--no-as-needed` so that ATen registers its CUDA kernels, and the
  libtorch rpath). Each of those files names its source.
- Not copied: the model, tokenizer, sampler and forecast code in `kronos-engine/src/` were written
  against this repository's Python code (`model/kronos.py`, `model/module.py`), which differs from
  the upstream code that rusty_kronos follows (see the README's "What changed from upstream"
  table). rusty_kronos was read as a reference for the `tch` API and for its probes of libtorch
  linking.

```text
MIT License

Copyright (c) 2025 ShiYu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Chunk seed derivation

`chunks::chunk_seed` reproduces NumPy's [SeedSequence](https://github.com/numpy/numpy/blob/v1.26.4/numpy/random/bit_generator.pyx)
for two nonnegative integers. Copyright (c) 2015 Melissa E. O'Neill and
Copyright (c) 2019 NumPy Developers. The MIT permission notice and disclaimer
printed above apply to this implementation as well.

## Crates linked at build time

`tch` and `torch-sys` 0.26.0 (MIT OR Apache-2.0), `serde`, `serde_json`, `thiserror` (MIT OR
Apache-2.0) and their dependencies, as pinned in `Cargo.lock`. libtorch itself is not distributed
here; it comes from the PyTorch installation the build points at (BSD-3-Clause).
