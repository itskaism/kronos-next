# Disabled ZIP compatibility API

This original, dependency-free crate implements only the signatures compiled by
`tch` and `torch-sys` 0.26.0. It is **not** upstream zip 0.6.6 and contains none of
its parser, extractor, encryption or compression code. The package name/version
satisfy those crates' unconditional `zip = "0.6"` requirements through the
workspace's local `[patch.crates-io]` override. It is never published.

`ZipArchive::new` fails before reading input; file creation, writes, flushing and
finishing an archive fail. There is no decompressor or filesystem extraction.
The upstream infallible writer constructor accepts and drops its writer without
writing bytes. `tch::Tensor::write_npz` opens/truncates its destination before it
calls this API; with a nonempty tensor list it returns an error. With an empty
list its upstream loop makes no archive operation and can return success with an
empty file. That file is not an NPZ archive. Do not use tch's NPZ entry points.

The engine reads `config.json` and `model.safetensors`. Ordinary NPY support in
tch is unchanged. The `download-libtorch` feature cannot unpack archives here;
provide the pinned libtorch separately, as the existing build and CI do.

Tests use I/O implementations that panic on any access to prove that archive
rejection consumes no input and emits no output. Compile-time compatibility is
checked by the complete engine build. Future tch API changes must be reviewed;
do not expand this into a replacement ZIP implementation. A future upstream
optional NPZ dependency can eliminate this crate entirely.
