//! Parity of kronos-engine with this repository's Python engine on the pinned checkpoints.
//!
//! Golden tensors come from `rust/parity/make_goldens.py` (see `rust/README.md`); the folder is
//! `KRONOS_GOLDEN_DIR`, or `rust/target/parity-goldens` when that is unset. Each device the goldens
//! were written for is tested on the same device here. Every comparison prints one line with its
//! name, shape, maximum absolute difference and tolerance (`cargo test -- --nocapture`).
//!
//! Tolerances: token ids, calendar stamps and normalisation statistics must be equal. Float tensors
//! pass when `|rust - python| <= atol + rtol * |python|` everywhere, with the bounds below; the two
//! sides run different libtorch builds (the tch-pinned release here, the project's torch in Python).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use kronos_engine::forecast::{normalization, normalize};
use kronos_engine::sampling::{draw, probabilities};
use kronos_engine::{
    calendar, Engine, FixedUniforms, ForecastRequest, InferenceOptions, Kronos, SamplingParams,
    Series, SplitMix64, UniformSource,
};
use serde_json::Value;
use tch::{Device, Kind, Tensor};

/// Normalised-space outputs: tokenizer decode, context, logits.
const MODEL_ATOL: f64 = 1e-4;
const MODEL_RTOL: f64 = 1e-5;
/// Sampling probabilities.
const PROB_ATOL: f64 = 1e-6;
/// De-normalised forecast values (prices near 2000, amounts near 3e5).
const FORECAST_ATOL: f64 = 1e-3;
const FORECAST_RTOL: f64 = 1e-5;

struct Goldens {
    root: PathBuf,
    meta: Value,
}

fn goldens() -> Goldens {
    let root = std::env::var_os("KRONOS_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/parity-goldens"));
    let meta_path = root.join("meta.json");
    let text = std::fs::read_to_string(&meta_path).unwrap_or_else(|e| {
        panic!(
            "golden tensors not found ({}: {e}); write them first with \
             `python rust/parity/make_goldens.py --out <dir>` and set KRONOS_GOLDEN_DIR=<dir>",
            meta_path.display()
        )
    });
    let meta: Value = serde_json::from_str(&text).expect("meta.json parses");
    if std::env::var("KRONOS_REQUIRE_CUDA").as_deref() == Ok("1") {
        assert!(
            tch::Cuda::is_available(),
            "CUDA parity required but native libtorch has no CUDA device"
        );
        assert!(
            meta["devices"].get("cuda").is_some(),
            "CUDA parity required but CUDA goldens are absent"
        );
        assert!(
            meta["synthetic_conditioned"]["devices"]
                .get("cuda")
                .is_some(),
            "CUDA parity required but conditioned CUDA goldens are absent"
        );
    }
    Goldens { root, meta }
}

impl Goldens {
    fn tensors(&self, relative: &str) -> HashMap<String, Tensor> {
        Tensor::read_safetensors(self.root.join(relative))
            .unwrap_or_else(|e| panic!("{relative}: {e}"))
            .into_iter()
            .collect()
    }

    fn checkpoint(&self, role: &str) -> PathBuf {
        PathBuf::from(
            self.meta["checkpoints"][role]["dir"]
                .as_str()
                .expect("checkpoint dir"),
        )
    }

    /// Devices the goldens cover that this libtorch build can run.
    fn devices(&self) -> Vec<(String, Device)> {
        let mut out = Vec::new();
        for name in self.meta["devices"].as_object().expect("devices").keys() {
            match name.as_str() {
                "cpu" => out.push((name.clone(), Device::Cpu)),
                "cuda" if tch::Cuda::is_available() => out.push((name.clone(), Device::Cuda(0))),
                "cuda" => println!("skipping cuda goldens: libtorch reports no CUDA device"),
                other => panic!("unknown golden device {other}"),
            }
        }
        out
    }

    fn engine(&self, device: Device) -> Engine {
        let mut engine = Engine::load(
            &self.checkpoint("model"),
            &self.checkpoint("tokenizer"),
            device,
        )
        .expect("checkpoints load");
        engine.max_context = self.meta["max_context"].as_i64().unwrap();
        engine.clip = self.meta["clip"].as_f64().unwrap() as f32;
        engine
    }
}

struct Comparison {
    max_abs: f64,
    pass: bool,
}

/// Compares on the CPU in float64 and prints one report line.
fn compare(label: &str, got: &Tensor, want: &Tensor, atol: f64, rtol: f64) -> Comparison {
    let got = got.to_device(Device::Cpu).to_kind(Kind::Double);
    let want = want.to_device(Device::Cpu).to_kind(Kind::Double);
    if got.size() != want.size() {
        println!("{label}: shape {:?} != {:?} FAIL", got.size(), want.size());
        return Comparison {
            max_abs: f64::INFINITY,
            pass: false,
        };
    }
    let diff = (&got - &want).abs();
    let max_abs = if diff.numel() == 0 {
        0.0
    } else {
        diff.max().double_value(&[])
    };
    let bound = want.abs() * rtol + atol;
    let pass = diff.le_tensor(&bound).all().int64_value(&[]) == 1 && !max_abs.is_nan();
    println!(
        "{label}: shape {:?} max_abs {max_abs:.3e} (atol {atol:.0e}, rtol {rtol:.0e}) {}",
        want.size(),
        if pass { "PASS" } else { "FAIL" }
    );
    Comparison { max_abs, pass }
}

fn assert_close(label: &str, got: &Tensor, want: &Tensor, atol: f64, rtol: f64) {
    let c = compare(label, got, want, atol, rtol);
    assert!(c.pass, "{label} differs: max_abs {:.3e}", c.max_abs);
}

fn assert_exact(label: &str, got: &Tensor, want: &Tensor) {
    assert_close(label, got, want, 0.0, 0.0);
}

fn bars(g: &Goldens) -> (Vec<[f64; 6]>, Vec<i64>) {
    let t = g.tensors("bars.safetensors");
    let values = Vec::<f64>::try_from(&t["values"].view([-1])).unwrap();
    let rows = values
        .chunks_exact(6)
        .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5]])
        .collect();
    (rows, Vec::<i64>::try_from(&t["wall_seconds"]).unwrap())
}

#[test]
fn components_match_python() {
    let g = goldens();
    let (_, wall) = bars(&g);
    for (name, device) in g.devices() {
        let _guard = tch::no_grad_guard();
        let engine = g.engine(device);
        let t = g.tensors(&format!("{name}/components.safetensors"));
        let on = |k: &str| t[k].to_device(device);
        let label = |k: &str| format!("{name} {k}");

        // Calendar stamps from wall-clock seconds against calc_time_stamps.
        let history = t["x_stamp"].size()[1] as usize;
        let stamps: Vec<i64> = wall[..history]
            .iter()
            .flat_map(|&s| calendar::stamp(s))
            .collect();
        let stamps = Tensor::from_slice(&stamps).view([1, history as i64, 5]);
        assert_exact(&label("x_stamp"), &stamps, &t["x_stamp"]);

        let (s1, s2) = engine.tokenizer.encode(&on("x_norm"));
        assert_exact(&label("s1_ids"), &s1, &t["s1_ids"]);
        assert_exact(&label("s2_ids"), &s2, &t["s2_ids"]);
        let decoded = engine.tokenizer.decode(&on("s1_ids"), &on("s2_ids"));
        assert_close(
            &label("decoded"),
            &decoded,
            &t["decoded"],
            MODEL_ATOL,
            MODEL_RTOL,
        );

        let (logits, context) =
            engine
                .model
                .decode_s1(&on("s1_ids"), &on("s2_ids"), &on("x_stamp"));
        assert_close(
            &label("s1_logits"),
            &logits,
            &t["s1_logits"],
            MODEL_ATOL,
            MODEL_RTOL,
        );
        assert_close(
            &label("context"),
            &context,
            &t["context"],
            MODEL_ATOL,
            MODEL_RTOL,
        );
        let s2_query = engine.model.decode_s2(&context, &on("s2_query"));
        assert_close(
            &label("s2_logits_query"),
            &s2_query,
            &t["s2_logits_query"],
            MODEL_ATOL,
            MODEL_RTOL,
        );
        let s2_full = engine.model.decode_s2(&context, &on("s1_ids"));
        assert_close(
            &label("s2_logits_full"),
            &s2_full,
            &t["s2_logits_full"],
            MODEL_ATOL,
            MODEL_RTOL,
        );

        // KV cache (`decode_s1_cached`): prefill, single-row appends, then one multi-row append.
        let (ids1, ids2, stamp) = (on("s1_ids"), on("s2_ids"), on("x_stamp"));
        let length = ids1.size()[1];
        let prefill = g.meta["cache_prefill"].as_i64().unwrap();
        let chunk = g.meta["cache_chunk"].as_i64().unwrap();
        let mut segments = vec![(0, prefill)];
        segments.extend((prefill..length - chunk).map(|row| (row, 1)));
        segments.push((length - chunk, chunk));
        let mut cache = engine.model.new_cache(1, engine.max_context);
        let mut cached_logits = Vec::new();
        let mut cached_context = Tensor::new();
        for (start, len) in segments {
            let (logits, context) = engine
                .model
                .decode_s1_cached(
                    &ids1.narrow(1, start, len),
                    &ids2.narrow(1, start, len),
                    &stamp.narrow(1, start, len),
                    &mut cache,
                )
                .expect("cache has room");
            cached_logits.push(logits);
            let query_len = (start + len).min(2);
            let query = ids1.narrow(1, start + len - query_len, query_len);
            let s2_cached = engine.model.decode_s2_cached(&mut cache, &query).unwrap();
            assert_close(
                &label("appended dependency suffix"),
                &s2_cached,
                &engine.model.decode_s2(&context, &query),
                MODEL_ATOL,
                MODEL_RTOL,
            );
            cached_context = context;
        }
        assert_close(
            &label("cached_s1_logits"),
            &Tensor::cat(&cached_logits, 1),
            &t["cached_s1_logits"],
            MODEL_ATOL,
            MODEL_RTOL,
        );
        assert_close(
            &label("cached_context"),
            &cached_context,
            &t["cached_context"],
            MODEL_ATOL,
            MODEL_RTOL,
        );
        for (key, query) in [
            ("s2_logits_query", on("s2_query")),
            ("s2_logits_full", ids1.shallow_clone()),
        ] {
            let actual = engine.model.decode_s2_cached(&mut cache, &query).unwrap();
            assert_close(
                &label(&format!("cached dependency {key}")),
                &actual,
                &t[key],
                MODEL_ATOL,
                MODEL_RTOL,
            );
        }
        // The cache never slides: rows beyond its capacity are refused.
        let over = engine.max_context - length + 1;
        assert!(engine
            .model
            .decode_s1_cached(
                &ids1.narrow(1, 0, over),
                &ids2.narrow(1, 0, over),
                &stamp.narrow(1, 0, over),
                &mut cache,
            )
            .is_err());

        // Negative control: one changed context token must fail the logits comparison.
        let perturbed = on("s1_ids").copy();
        let _ = perturbed.narrow(1, 200, 1).fill_(17);
        assert_ne!(
            t["s1_ids"].int64_value(&[0, 200]),
            17,
            "control token must differ"
        );
        let (logits, _) = engine
            .model
            .decode_s1(&perturbed, &on("s2_ids"), &on("x_stamp"));
        let control = compare(
            &label("negative control s1_logits (token 200 changed)"),
            &logits,
            &t["s1_logits"],
            MODEL_ATOL,
            MODEL_RTOL,
        );
        assert!(!control.pass, "a changed token went unnoticed");
    }
}

#[test]
fn sampler_matches_python() {
    let g = goldens();
    for (name, device) in g.devices() {
        let t = g.tensors(&format!("{name}/sampler.safetensors"));
        let logits = t["logits"].to_device(device);
        let uniforms = t["uniforms"].to_device(device);
        for setting in g.meta["sampler_settings"].as_array().unwrap() {
            let key = setting["name"].as_str().unwrap();
            let params = SamplingParams {
                temperature: setting["T"].as_f64().unwrap(),
                top_k: setting["top_k"].as_i64().unwrap(),
                top_p: setting["top_p"].as_f64().unwrap(),
            };
            let probs = probabilities(&logits, &params);
            assert_close(
                &format!("{name} probs_{key}"),
                &probs,
                &t[&format!("probs_{key}")],
                PROB_ATOL,
                0.0,
            );
            let ids = draw(&probs, &uniforms);
            assert_exact(
                &format!("{name} ids_{key}"),
                &ids,
                &t[&format!("ids_{key}")],
            );
        }
        // Negative control: other uniforms must give other ids.
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
        };
        let shifted = (&uniforms + 0.37).fmod(1.0) + 1e-3;
        let ids = draw(&probabilities(&logits, &params), &shifted);
        let control = compare(
            &format!("{name} negative control ids_plain (uniforms shifted)"),
            &ids,
            &t["ids_plain"],
            0.0,
            0.0,
        );
        assert!(!control.pass, "shifted uniforms gave the same ids");
    }
}

struct Case {
    series: Series,
    request: ForecastRequest,
    uniforms: Option<Vec<f32>>,
}

fn case(g: &Goldens, spec: &Value, tensors: &HashMap<String, Tensor>) -> Case {
    let (values, wall) = bars(g);
    let history = spec["history"].as_array().unwrap();
    let (start, end) = (
        history[0].as_u64().unwrap() as usize,
        history[1].as_u64().unwrap() as usize,
    );
    let pred_len = spec["pred_len"].as_i64().unwrap();
    let uniforms = (spec["sampler"] == "inverse_cdf")
        .then(|| Vec::<f32>::try_from(&tensors["uniforms"]).unwrap());
    Case {
        series: Series {
            wall_seconds: wall[start..end].to_vec(),
            values: values[start..end].to_vec(),
        },
        request: ForecastRequest {
            pred_len,
            sample_count: spec["sample_count"].as_i64().unwrap(),
            sampling: SamplingParams {
                temperature: spec["T"].as_f64().unwrap(),
                top_k: spec["top_k"].as_i64().unwrap(),
                top_p: spec["top_p"].as_f64().unwrap(),
            },
            future_wall_seconds: wall[end..end + pred_len as usize].to_vec(),
            use_cache: spec["use_cache"].as_bool().unwrap(),
        },
        uniforms,
    }
}

fn source(case: &Case) -> Box<dyn UniformSource> {
    match &case.uniforms {
        Some(u) => Box::new(FixedUniforms::new(u.clone())),
        // Greedy cases (top_k = 1) do not depend on the uniforms.
        None => Box::new(SplitMix64::new(0)),
    }
}

#[test]
fn path_summaries_match_python_goldens() {
    let g = goldens();
    for (device_name, _) in g.devices() {
        for spec in g.meta["devices"][&device_name]["cases"].as_array().unwrap() {
            let name = spec["name"].as_str().unwrap();
            let t = g.tensors(&format!("{device_name}/forecast_{name}.safetensors"));
            let levels = Vec::<f64>::try_from(&t["quantile_levels"]).unwrap();
            let out = kronos_engine::ForecastOutput {
                sample_count: t["raw"].size()[0] as usize,
                pred_len: t["raw"].size()[1] as usize,
                raw: Vec::<f32>::try_from(t["raw"].view([-1])).unwrap(),
                repaired: Vec::<f32>::try_from(t["repaired"].view([-1])).unwrap(),
                s1_tokens: vec![],
                s2_tokens: vec![],
                normalization: kronos_engine::Normalization {
                    mean: [0.0; 6],
                    std: [1.0; 6],
                },
            };
            for (kind, repaired) in [("raw", false), ("repaired", true)] {
                let values: Vec<f64> = out
                    .quantiles(&levels, repaired)
                    .unwrap()
                    .into_iter()
                    .flat_map(|q| q.values.into_iter().flatten())
                    .collect();
                assert_close(
                    &format!("{device_name} {name} NumPy quantiles {kind}"),
                    &Tensor::from_slice(&values).view([
                        levels.len() as i64,
                        out.pred_len as i64,
                        6,
                    ]),
                    &t[&format!("quantiles_{kind}")],
                    1e-10,
                    1e-14,
                );
                let truth = Vec::<f64>::try_from(&t["score_truth"]).unwrap();
                let scores: Vec<_> = out
                    .score_channel(3, &truth, 0.9, repaired)
                    .unwrap()
                    .into_iter()
                    .flat_map(|s| [s.crps, s.interval_score, f64::from(s.covered), s.width])
                    .collect();
                assert_close(
                    &format!("{device_name} {name} scores {kind}"),
                    &Tensor::from_slice(&scores).view([-1, 4]),
                    &t[&format!("scores_{kind}")],
                    1e-9,
                    1e-12,
                );
                use kronos_engine::path_risk::Touch;
                let bounds = Vec::<f64>::try_from(&t["risk_levels"]).unwrap();
                let hits = out.first_touch(bounds[0], bounds[1], repaired).unwrap();
                let exc = out.excursions(bounds[2], repaired).unwrap();
                for (key, values) in [
                    ("volatility", out.volatility(repaired).unwrap()),
                    ("favorable", exc.iter().map(|x| x.favorable).collect()),
                    ("adverse", exc.iter().map(|x| x.adverse).collect()),
                ] {
                    assert_close(
                        &format!("{device_name} {name} {key} {kind}"),
                        &Tensor::from_slice(&values),
                        &t[&format!("{key}_{kind}")],
                        1e-12,
                        1e-12,
                    );
                }
                let codes: Vec<i64> = hits
                    .iter()
                    .map(|h| match h.outcome {
                        Touch::Neither => 0,
                        Touch::Lower => 1,
                        Touch::Upper => 2,
                        Touch::Both => 3,
                    })
                    .collect();
                let steps: Vec<i64> = hits
                    .iter()
                    .map(|h| h.step.map_or(-1, |s| s as i64))
                    .collect();
                assert_eq!(
                    codes,
                    Vec::<i64>::try_from(&t[&format!("touch_{kind}")]).unwrap()
                );
                assert_eq!(
                    steps,
                    Vec::<i64>::try_from(&t[&format!("step_{kind}")]).unwrap()
                );
            }
        }
    }
}

#[test]
fn forecasts_match_python() {
    let g = goldens();
    for (name, device) in g.devices() {
        let engine = g.engine(device);
        for spec in g.meta["devices"][&name]["cases"].as_array().unwrap() {
            let case_name = spec["name"].as_str().unwrap();
            let t = g.tensors(&format!("{name}/forecast_{case_name}.safetensors"));
            let c = case(&g, spec, &t);
            let label = |k: &str| format!("{name} {case_name} {k}");
            let (n, h) = (c.request.sample_count, c.request.pred_len);

            // Normalisation: the rows the predictor consumes, float32 statistics, clipped values.
            let consumed = c.series.values.len().min(engine.max_context as usize);
            let x: Vec<[f32; 6]> = c.series.values[c.series.values.len() - consumed..]
                .iter()
                .map(|r| r.map(|v| v as f32))
                .collect();
            let stats = normalization(&x);
            assert_exact(
                &label("norm_mean"),
                &Tensor::from_slice(&stats.mean),
                &t["norm_mean"],
            );
            assert_exact(
                &label("norm_std"),
                &Tensor::from_slice(&stats.std),
                &t["norm_std"],
            );
            let x_norm = Tensor::from_slice(&normalize(&x, &stats, engine.clip)).view([
                1,
                consumed as i64,
                6,
            ]);
            assert_exact(&label("x_norm"), &x_norm, &t["x_norm"]);

            let mut uniforms = source(&c);
            let out = engine
                .forecast(&c.series, &c.request, uniforms.as_mut())
                .expect("forecast runs");
            let shape = |v: &[f32], dims: &[i64]| Tensor::from_slice(v).view(dims);
            let tokens = |v: &[i64]| Tensor::from_slice(v).view([h, n]);
            assert_exact(
                &label("s1_tokens"),
                &tokens(&out.s1_tokens),
                &t["s1_tokens"],
            );
            assert_exact(
                &label("s2_tokens"),
                &tokens(&out.s2_tokens),
                &t["s2_tokens"],
            );
            let raw = shape(&out.raw, &[n, h, 6]);
            assert_close(&label("raw"), &raw, &t["raw"], FORECAST_ATOL, FORECAST_RTOL);
            let repaired = shape(&out.repaired, &[n, h, 6]);
            assert_close(
                &label("repaired"),
                &repaired,
                &t["repaired"],
                FORECAST_ATOL,
                FORECAST_RTOL,
            );
            assert_close(
                &label("mean"),
                &shape(&out.mean(), &[h, 6]),
                &t["mean"],
                FORECAST_ATOL,
                FORECAST_RTOL,
            );

            if c.request.use_cache {
                // The cache must not change any draw: the same uniforms give the same ids without it.
                let mut plain = c.request.clone();
                plain.use_cache = false;
                let out_plain = engine
                    .forecast(&c.series, &plain, source(&c).as_mut())
                    .expect("forecast runs");
                assert_exact(
                    &label("s1_tokens cache on against off"),
                    &tokens(&out.s1_tokens),
                    &tokens(&out_plain.s1_tokens),
                );
                assert_exact(
                    &label("s2_tokens cache on against off"),
                    &tokens(&out.s2_tokens),
                    &tokens(&out_plain.s2_tokens),
                );
            }

            if case_name.starts_with("greedy_400") {
                // Negative control: the last close 1% higher must fail the comparison.
                let mut perturbed = c.series.clone();
                perturbed.values.last_mut().unwrap()[3] *= 1.01;
                let out = engine
                    .forecast(&perturbed, &c.request, source(&c).as_mut())
                    .expect("forecast runs");
                let control = compare(
                    &label("negative control raw (last close +1%)"),
                    &shape(&out.raw, &[n, h, 6]),
                    &t["raw"],
                    FORECAST_ATOL,
                    FORECAST_RTOL,
                );
                assert!(!control.pass, "a changed input went unnoticed");
            }
        }
    }
}

#[test]
fn synthetic_conditioned_components_and_forecasts_match_python() {
    let g = goldens();
    let directory = g.meta["synthetic_conditioned"]["dir"]
        .as_str()
        .expect("regenerate goldens to include the synthetic conditioned fixture");
    let folder = g.root.join(directory);
    let _guard = tch::no_grad_guard();
    for (device_name, device) in g.devices() {
        assert!(
            g.meta["synthetic_conditioned"]["devices"]
                .get(&device_name)
                .is_some(),
            "conditioned goldens must cover every requested device"
        );
        let model = Kronos::load(&folder.join("model"), device).unwrap();
        assert_eq!(model.config.timeframes, ["H1", "M5"]);
        let mut engine =
            Engine::load(&folder.join("model"), &folder.join("tokenizer"), device).unwrap();
        engine.max_context = 8;
        for (name, id) in [("H1", 4), ("M5", 1)] {
            assert_eq!(model.timeframe_id(Some(name)).unwrap(), Some(id));
            let tensors = g.tensors(&format!(
                "{directory}/{device_name}/components_{name}.safetensors"
            ));
            let first = tensors["s1_ids"].to_device(device);
            let second = tensors["s2_ids"].to_device(device);
            let stamp = tensors["x_stamp"].to_device(device);
            model.check_inputs(&first, &second, &stamp).unwrap();
            let (logits, context) = model.decode_s1(&first, &second, &stamp);
            for (key, actual) in [
                ("s1_logits", logits),
                ("context", context.shallow_clone()),
                (
                    "s2_logits_query",
                    model.decode_s2(&context, &tensors["s2_query"].to_device(device)),
                ),
                ("s2_logits_full", model.decode_s2(&context, &first)),
            ] {
                assert_close(
                    &format!("synthetic {device_name} {name} {key}"),
                    &actual,
                    &tensors[key],
                    MODEL_ATOL,
                    MODEL_RTOL,
                );
            }
            let changed = stamp.copy();
            let _ = changed.narrow(2, 5, 1).fill_(if id == 4 { 1 } else { 4 });
            let (other, _) = model.decode_s1(&first, &second, &changed);
            assert!(
                !other.to_device(Device::Cpu).allclose(
                    &tensors["s1_logits"],
                    MODEL_RTOL,
                    MODEL_ATOL,
                    false
                ),
                "changing identity must be visible in component outputs"
            );
            for (case_name, top_k, top_p) in [("greedy", 1, 1.0), ("sampled", 0, 0.9)] {
                for use_cache in [false, true] {
                    let suffix = if use_cache { "_cache" } else { "" };
                    let tensors = g.tensors(&format!(
                        "{directory}/{device_name}/forecast_{name}_{case_name}{suffix}.safetensors"
                    ));
                    let values = Vec::<f64>::try_from(tensors["values"].view([-1])).unwrap();
                    let rows: Vec<[f64; 6]> = values
                        .chunks_exact(6)
                        .map(|row| row.try_into().unwrap())
                        .collect();
                    let wall = Vec::<i64>::try_from(&tensors["wall_seconds"]).unwrap();
                    let series = Series {
                        values: rows[..5].to_vec(),
                        wall_seconds: wall[..5].to_vec(),
                    };
                    let request = ForecastRequest {
                        pred_len: 9,
                        use_cache,
                        sample_count: 2,
                        future_wall_seconds: wall[5..].to_vec(),
                        sampling: SamplingParams {
                            temperature: 1.0,
                            top_k,
                            top_p,
                        },
                    };
                    let mut uniforms: Box<dyn UniformSource> = match tensors.get("uniforms") {
                        Some(values) => {
                            Box::new(FixedUniforms::new(Vec::<f32>::try_from(values).unwrap()))
                        }
                        None => Box::new(SplitMix64::new(7)),
                    };
                    let output = engine
                        .forecast_with_options(
                            &series,
                            &request,
                            uniforms.as_mut(),
                            InferenceOptions {
                                timeframe: Some(name),
                            },
                        )
                        .unwrap();
                    for (key, values) in [
                        ("s1_tokens", output.s1_tokens),
                        ("s2_tokens", output.s2_tokens),
                    ] {
                        assert_exact(&format!("synthetic {device_name} {name} {case_name} cache={use_cache} {key}"),
                                     &Tensor::from_slice(&values).view([9, 2]), &tensors[key]);
                    }
                    for (key, values) in [("raw", output.raw), ("repaired", output.repaired)] {
                        assert_close(&format!("synthetic {device_name} {name} {case_name} cache={use_cache} {key}"),
                                     &Tensor::from_slice(&values).view([2, 9, 6]), &tensors[key], FORECAST_ATOL, FORECAST_RTOL);
                    }
                }
            }
        }
    }
}
