mod linker {
    include!("build.rs");
    pub fn emit() {
        main()
    }
}
fn main() {
    use std::{env, path::PathBuf, process::Command};
    linker::emit();
    for name in [
        "LIBTORCH_INCLUDE",
        "LIBTORCH_CXX11_ABI",
        "LIBTORCH_USE_PYTORCH",
        "PYO3_PYTHON",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=src/torch_rng.cpp");
    println!("cargo:rerun-if-changed=build.rs");
    let mut abi = env::var("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".into());
    let root = if env::var_os("LIBTORCH_USE_PYTORCH").is_some() {
        let py = env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());
        let output = Command::new(py).args(["-c", "import pathlib,torch;print(pathlib.Path(torch.__file__).parent);print(int(torch.compiled_with_cxx11_abi()))"]).output().expect("locating PyTorch headers");
        assert!(
            output.status.success(),
            "cannot locate selected PyTorch headers"
        );
        let info = String::from_utf8(output.stdout).expect("PyTorch path is UTF-8");
        let (path, flag) = info.trim().rsplit_once('\n').expect("PyTorch path and ABI");
        abi = flag.trim().into();
        PathBuf::from(path.trim())
    } else {
        env::var_os("LIBTORCH_INCLUDE")
            .or_else(|| env::var_os("LIBTORCH"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/usr"))
    };
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(root.join("include"))
        .define("_GLIBCXX_USE_CXX11_ABI", abi.as_str())
        .file("src/torch_rng.cpp")
        .compile("kronos_rng");
}
