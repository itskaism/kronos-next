// Adapted from ian-p-johnson/rusty_kronos (MIT), rust/crates/kronos-core/build.rs at commit dccf701;
// see THIRD_PARTY_NOTICES.md.
//
// Nothing in Rust references a symbol of libtorch_cuda, so the linker's --as-needed pass drops it and
// ATen never registers its CUDA kernels ("Could not run 'aten::empty.memory_format' ... CUDA backend").
// Linking it again with --no-as-needed keeps it. A CPU-only libtorch has no libtorch_cuda: nothing
// extra is linked and tch reports CUDA as unavailable. The rpath lets the binaries and tests find
// libtorch without LD_LIBRARY_PATH. Link arguments only apply to this package's own binaries and
// tests, so kronos-cli carries the same build script.
fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    let Ok(libtorch) = std::env::var("LIBTORCH") else {
        return;
    };
    let lib = std::path::Path::new(&libtorch).join("lib");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    if lib.join("libtorch_cuda.so").exists() {
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
        println!("cargo:rustc-link-arg=-Wl,-ltorch_cuda");
    }
}
