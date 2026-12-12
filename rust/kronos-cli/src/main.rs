//! `kronos-rs`: forecast a CSV of bars with kronos-engine, or time a repeated forecast.

use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use kronos_engine::calendar::{civil_from_days, parse_timestamp, ClockKind};
use kronos_engine::forecast::COLUMNS;
use kronos_engine::token_draws::{GeneratorKind, Seeded};
use kronos_engine::{
    Engine, ForecastOutput, ForecastRequest, InferenceOptions, SamplingParams, Series,
};
use tch::Device;

const USAGE: &str = "\
usage:
  kronos-rs forecast --model DIR --tokenizer DIR --data CSV [options] [--out CSV] [--paths-out CSV]
  kronos-rs forecast-json --model DIR --tokenizer DIR --request FILE|- [--out JSON] [--device D]
  kronos-rs bench    --model DIR --tokenizer DIR --data CSV [options] [--reps 7] [--warmup 1]

The CSV needs a header with a timestamp column (timestamps, timestamp, date or time) and open, high,
low, close; volume and amount are optional and imputed as in KronosPredictor when missing.
Timestamps must be consistently timezone-naive or UTC (Z/+00:00), at whole-second precision.

options:
  --history-rows N   use the first N rows as history (default: all rows); later rows of the file
                     only supply the forecast timestamps
  --pred-len N       forecast bars (default 60)
  --samples N        sample paths (default 1)
  --temperature T    (default 1.0)
  --top-k K          0 disables (default 0)
  --top-p P          1.0 disables (default 0.9)
  --seed S           seed for the draw generator (default: random)
  --generator NAME   splitmix64 (default) or torch-multinomial
  --chunk-size N     stream draws in chunks of at most N paths (default: all at once)
  --max-context N    (default 512)
  --timeframe NAME   exact supported name, required only by a conditioned checkpoint
  --step-seconds S   spacing of forecast timestamps beyond the file (default: last spacing)
  --device D         auto, cpu or cuda (default auto)
  --use-cache        append-only KV cache until the window slides (default off, as in Python)
  --quantiles Q,...  output pointwise raw-path quantiles instead of the repaired-path mean
  --quantiles-repaired  compute quantiles on repaired paths (requires --quantiles)";

/// Options without a value.
const SWITCHES: [&str; 2] = ["use-cache", "quantiles-repaired"];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}\n\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

struct Options {
    values: HashMap<String, String>,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut values = HashMap::new();
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            let Some(name) = flag.strip_prefix("--") else {
                return Err(format!("unexpected argument {flag}"));
            };
            if SWITCHES.contains(&name) {
                values.insert(name.to_string(), "true".to_string());
                continue;
            }
            let value = it.next().ok_or(format!("{flag} needs a value"))?;
            values.insert(name.to_string(), value.clone());
        }
        Ok(Self { values })
    }

    fn text(&self, name: &str) -> Result<&str, String> {
        self.values
            .get(name)
            .map(String::as_str)
            .ok_or(format!("--{name} is required"))
    }

    fn get<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.values.get(name) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{name}: cannot parse {v:?}")),
        }
    }
}

struct Table {
    wall_seconds: Vec<i64>,
    series: Series,
    clock_kind: ClockKind,
}

fn read_csv(path: &str) -> Result<Table, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    parse_csv(&text, path)
}

fn parse_csv(text: &str, path: &str) -> Result<Table, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines
        .next()
        .ok_or(format!("{path}: empty file"))?
        .split(',')
        .map(str::trim)
        .collect();
    let find = |name: &str| header.iter().position(|h| *h == name);
    let time_col = ["timestamps", "timestamp", "date", "time"]
        .iter()
        .find_map(|n| find(n))
        .ok_or("no timestamp column")?;
    let ohlc_cols = ["open", "high", "low", "close"]
        .iter()
        .map(|n| find(n).ok_or(format!("no {n} column")))
        .collect::<Result<Vec<_>, _>>()?;
    let (volume_col, amount_col) = (find("volume"), find("amount"));

    let mut wall = Vec::new();
    let mut clock_kind = None;
    let mut ohlc = Vec::new();
    let (mut volume, mut amount) = (Vec::new(), Vec::new());
    for (row, line) in lines.enumerate() {
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        let cell = |col: usize| -> Result<f64, String> {
            cells.get(col).and_then(|c| c.parse().ok()).ok_or(format!(
                "row {}: bad number in column {}",
                row + 1,
                header[col]
            ))
        };
        let stamp = cells.get(time_col).copied().unwrap_or("");
        let parsed = parse_timestamp(stamp).ok_or(format!(
            "row {}: bad timestamp {stamp:?}; expected a valid naive or UTC timestamp at whole-second precision",
            row + 1
        ))?;
        if clock_kind.is_some_and(|kind| kind != parsed.clock_kind) {
            return Err(format!(
                "row {}: cannot mix naive and UTC timestamps",
                row + 1
            ));
        }
        clock_kind = Some(parsed.clock_kind);
        wall.push(parsed.wall_seconds);
        ohlc.push([
            cell(ohlc_cols[0])?,
            cell(ohlc_cols[1])?,
            cell(ohlc_cols[2])?,
            cell(ohlc_cols[3])?,
        ]);
        if let Some(c) = volume_col {
            volume.push(cell(c)?);
        }
        if let Some(c) = amount_col {
            amount.push(cell(c)?);
        }
    }
    let series = Series::from_columns(
        wall.clone(),
        &ohlc,
        volume_col.map(|_| volume.as_slice()),
        amount_col.map(|_| amount.as_slice()),
    );
    Ok(Table {
        wall_seconds: wall,
        series,
        clock_kind: clock_kind.unwrap_or(ClockKind::Naive),
    })
}

fn format_wall(seconds: i64, kind: ClockKind) -> String {
    let (y, m, d) = civil_from_days(seconds.div_euclid(86_400));
    let s = seconds.rem_euclid(86_400);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}{}",
        s / 3600,
        s / 60 % 60,
        s % 60,
        if kind == ClockKind::Utc { "Z" } else { "" }
    )
}

fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    hasher.finish()
}

fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|_| "n/a".into())
}

fn synchronize(device: Device) {
    if let Device::Cuda(index) = device {
        tch::Cuda::synchronize(index as i64);
    }
}

struct Setup {
    engine: Engine,
    series: Series,
    request: ForecastRequest,
    seed: u64,
    generator: GeneratorKind,
    chunk_size: Option<i64>,
    clock_kind: ClockKind,
    timeframe: Option<String>,
}

fn generator(o: &Options) -> Result<GeneratorKind, String> {
    match o.values.get("generator").map(String::as_str) {
        None | Some("splitmix64") => Ok(GeneratorKind::NativeSplitmix64InverseCdf),
        Some("torch-multinomial" | "torch_multinomial") => Ok(GeneratorKind::TorchMultinomial),
        Some(other) => Err(format!(
            "--generator must be splitmix64 or torch-multinomial, got {other:?}"
        )),
    }
}

fn chunk_size(o: &Options) -> Result<Option<i64>, String> {
    match o.values.get("chunk-size") {
        None => Ok(None),
        Some(raw) => {
            let value: usize = raw
                .parse()
                .map_err(|_| format!("--chunk-size: cannot parse {raw:?}"))?;
            if value == 0 {
                return Err("--chunk-size must be a positive integer".into());
            }
            let value = i64::try_from(value)
                .map_err(|_| format!("--chunk-size: value {value} exceeds i64 range"))?;
            Ok(Some(value))
        }
    }
}

fn device(o: &Options) -> Result<Device, String> {
    match o.get("device", "auto".to_string())?.as_str() {
        "auto" => Ok(Device::cuda_if_available()),
        "cpu" => Ok(Device::Cpu),
        "cuda" if tch::Cuda::is_available() => Ok(Device::Cuda(0)),
        "cuda" => Err("CUDA is not available to libtorch".into()),
        other => Err(format!("unknown device {other}")),
    }
}

fn setup(o: &Options) -> Result<Setup, String> {
    let generator = generator(o)?;
    let chunk_size = chunk_size(o)?;
    let device = device(o)?;
    let mut engine = Engine::load(
        &PathBuf::from(o.text("model")?),
        &PathBuf::from(o.text("tokenizer")?),
        device,
    )
    .map_err(|e| e.to_string())?;
    engine.max_context = o.get("max-context", 512)?;
    let timeframe = o.values.get("timeframe").cloned();
    engine
        .model
        .timeframe_id(timeframe.as_deref())
        .map_err(|e| e.to_string())?;

    let table = read_csv(o.text("data")?)?;
    let rows = table.wall_seconds.len();
    let history_rows = o.get("history-rows", rows)?;
    if history_rows == 0 || history_rows > rows {
        return Err(format!("--history-rows must be in 1..={rows}"));
    }
    let pred_len: usize = o.get("pred-len", 60)?;
    let mut future: Vec<i64> = table.wall_seconds[history_rows..]
        .iter()
        .take(pred_len)
        .copied()
        .collect();
    let last_step = if history_rows >= 2 {
        table.wall_seconds[history_rows - 1] - table.wall_seconds[history_rows - 2]
    } else {
        0
    };
    let step: i64 = o.get("step-seconds", last_step)?;
    if future.len() < pred_len && step <= 0 {
        return Err("cannot extend forecast timestamps: give --step-seconds".into());
    }
    while future.len() < pred_len {
        let last = future
            .last()
            .copied()
            .unwrap_or(table.wall_seconds[history_rows - 1]);
        future.push(
            last.checked_add(step)
                .ok_or("forecast timestamp overflow")?,
        );
    }
    let mut series = table.series;
    series.wall_seconds.truncate(history_rows);
    series.values.truncate(history_rows);
    let request = ForecastRequest {
        pred_len: pred_len as i64,
        sample_count: o.get("samples", 1)?,
        sampling: SamplingParams {
            temperature: o.get("temperature", 1.0)?,
            top_k: o.get("top-k", 0)?,
            top_p: o.get("top-p", 0.9)?,
        },
        future_wall_seconds: future,
        use_cache: o.get("use-cache", false)?,
    };
    let seed = match o.values.get("seed") {
        Some(_) => o.get("seed", 0u64)?,
        None => random_seed(),
    };
    Ok(Setup {
        engine,
        series,
        request,
        seed,
        generator,
        chunk_size,
        clock_kind: table.clock_kind,
        timeframe,
    })
}

fn quantile_levels(o: &Options) -> Result<Option<Vec<f64>>, String> {
    match o.values.get("quantiles") {
        None if o.values.contains_key("quantiles-repaired") => {
            Err("--quantiles-repaired requires --quantiles".into())
        }
        None => Ok(None),
        Some(text) => {
            let levels: Vec<f64> = text
                .split(',')
                .map(|level| {
                    level.trim().parse().map_err(|_| {
                        "--quantiles needs comma-separated numbers in [0, 1]".to_string()
                    })
                })
                .collect::<Result<_, _>>()?;
            if levels.is_empty()
                || levels.len() > 32
                || levels
                    .iter()
                    .any(|q| !q.is_finite() || !(0.0..=1.0).contains(q))
            {
                return Err("--quantiles needs 1..=32 finite numbers in [0, 1]".into());
            }
            Ok(Some(levels))
        }
    }
}

fn forecast_csv(
    output: &ForecastOutput,
    times: &[i64],
    clock: ClockKind,
    levels: Option<&[f64]>,
    repaired: bool,
) -> Result<String, String> {
    if let Some(levels) = levels {
        let mut csv = format!("quantile,timestamps,{}\n", COLUMNS.join(","));
        for quantile in output
            .quantiles(levels, repaired)
            .map_err(|e| e.to_string())?
        {
            for (row, &time) in quantile.values.iter().zip(times) {
                let cells: Vec<_> = row.iter().map(f64::to_string).collect();
                csv.push_str(&format!(
                    "{},{},{}\n",
                    quantile.level,
                    format_wall(time, clock),
                    cells.join(",")
                ));
            }
        }
        Ok(csv)
    } else {
        let mut csv = format!("timestamps,{}\n", COLUMNS.join(","));
        for (row, &time) in output.mean().chunks_exact(6).zip(times) {
            let cells: Vec<_> = row.iter().map(f32::to_string).collect();
            csv.push_str(&format!(
                "{},{}\n",
                format_wall(time, clock),
                cells.join(",")
            ));
        }
        Ok(csv)
    }
}

fn execute_forecast(s: &Setup) -> Result<ForecastOutput, String> {
    let options = InferenceOptions {
        timeframe: s.timeframe.as_deref(),
    };
    let mut seeded = Seeded(s.generator, s.seed);
    let Some(chunk_size) = s.chunk_size else {
        return s
            .engine
            .forecast_with_options(&s.series, &s.request, &mut seeded, options)
            .map_err(|e| e.to_string());
    };
    let mut sample_count = 0usize;
    let mut pred_len = 0usize;
    let mut raw = Vec::new();
    let mut repaired = Vec::new();
    let mut normalization = None;
    s.engine
        .visit_chunks(
            &s.series,
            &s.request,
            options,
            seeded,
            chunk_size,
            |_, out| {
                out.validate_paths()?;
                if normalization.is_none() {
                    pred_len = out.pred_len;
                    normalization = Some(out.normalization.clone());
                    if let Some(total) = usize::try_from(s.request.sample_count)
                        .ok()
                        .and_then(|n| n.checked_mul(pred_len))
                        .and_then(|n| n.checked_mul(6))
                    {
                        raw.reserve(total);
                        repaired.reserve(total);
                    }
                }
                sample_count += out.sample_count;
                raw.extend_from_slice(&out.raw);
                repaired.extend_from_slice(&out.repaired);
                Ok(())
            },
        )
        .map_err(|e| e.to_string())?;
    let normalization = normalization.ok_or("no forecast chunks produced")?;
    Ok(ForecastOutput {
        sample_count,
        pred_len,
        raw,
        repaired,
        s1_tokens: Vec::new(),
        s2_tokens: Vec::new(),
        normalization,
    })
}

fn forecast(o: &Options) -> Result<(), String> {
    let levels = quantile_levels(o)?;
    let s = setup(o)?;
    let output = execute_forecast(&s)?;
    let csv = forecast_csv(
        &output,
        &s.request.future_wall_seconds,
        s.clock_kind,
        levels.as_deref(),
        o.get("quantiles-repaired", false)?,
    )?;
    match o.values.get("out") {
        Some(path) => std::fs::write(path, &csv).map_err(|e| format!("{path}: {e}"))?,
        None => print!("{csv}"),
    }
    if let Some(path) = o.values.get("paths-out") {
        let mut paths = format!("path,timestamps,{}\n", COLUMNS.join(","));
        for (p, path_rows) in output.raw.chunks_exact(output.pred_len * 6).enumerate() {
            for (row, &t) in path_rows
                .chunks_exact(6)
                .zip(&s.request.future_wall_seconds)
            {
                let cells: Vec<String> = row.iter().map(f32::to_string).collect();
                paths.push_str(&format!(
                    "{p},{},{}\n",
                    format_wall(t, s.clock_kind),
                    cells.join(",")
                ));
            }
        }
        std::fs::write(path, paths).map_err(|e| format!("{path}: {e}"))?;
    }
    eprintln!("seed {}", s.seed);
    Ok(())
}

fn bench(o: &Options) -> Result<(), String> {
    let s = setup(o)?;
    let reps: usize = o.get("reps", 7)?;
    let warmup: usize = o.get("warmup", 1)?;
    let device = s.engine.device();
    let load_before = load_average();
    let mut times = Vec::with_capacity(reps);
    for i in 0..warmup + reps {
        synchronize(device);
        let started = Instant::now();
        let options = InferenceOptions {
            timeframe: s.timeframe.as_deref(),
        };
        let mut seeded = Seeded(s.generator, s.seed);
        if let Some(chunk_size) = s.chunk_size {
            s.engine
                .visit_chunks(
                    &s.series,
                    &s.request,
                    options,
                    seeded,
                    chunk_size,
                    |_, _| Ok(()),
                )
                .map_err(|e| e.to_string())?;
        } else {
            s.engine
                .forecast_with_options(&s.series, &s.request, &mut seeded, options)
                .map_err(|e| e.to_string())?;
        }
        synchronize(device);
        if i >= warmup {
            times.push(started.elapsed().as_secs_f64());
        }
    }
    let load_after = load_average();
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.is_empty() {
        f64::NAN
    } else if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    };
    let r = &s.request;
    // setup checked this name against the fixed canonical registry, so it needs no JSON escaping.
    let timeframe = s
        .timeframe
        .as_ref()
        .map_or_else(|| "null".to_owned(), |name| format!("\"{name}\""));
    let generator_name = match s.generator {
        GeneratorKind::NativeSplitmix64InverseCdf => "splitmix64",
        GeneratorKind::TorchMultinomial => "torch-multinomial",
    };
    let chunk_size = s
        .chunk_size
        .map_or_else(|| "null".to_owned(), |n| n.to_string());
    println!(
        "{{\"engine\":\"kronos-engine (Rust, tch)\",\"device\":\"{device:?}\",\"torch_threads\":{},\
         \"history\":{},\"pred_len\":{},\"samples\":{},\"T\":{},\"top_k\":{},\"top_p\":{},\
         \"generator\":\"{generator_name}\",\"chunk_size\":{chunk_size},\
         \"max_context\":{},\"use_cache\":{},\"timeframe\":{timeframe},\"warmup\":{warmup},\"reps\":{reps},\"times_s\":{:?},\"median_s\":{median:.4},\
         \"min_s\":{:.4},\"max_s\":{:.4},\"loadavg_before\":\"{load_before}\",\"loadavg_after\":\"{load_after}\"}}",
        tch::get_num_threads(),
        s.series.values.len(),
        r.pred_len,
        r.sample_count,
        r.sampling.temperature,
        r.sampling.top_k,
        r.sampling.top_p,
        s.engine.max_context,
        r.use_cache,
        times.iter().map(|t| (t * 1e4).round() / 1e4).collect::<Vec<_>>(),
        sorted.first().copied().unwrap_or(f64::NAN),
        sorted.last().copied().unwrap_or(f64::NAN),
    );
    Ok(())
}

fn forecast_json(o: &Options) -> Result<(), String> {
    use kronos_engine::interchange::{
        forecast_batch, parse_request, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES,
    };
    if o.values.contains_key("timeframe") {
        return Err(
            "forecast-json takes timeframe per series in JSON, not as a --timeframe flag".into(),
        );
    }
    let input: Box<dyn Read> = match o.text("request")? {
        "-" => Box::new(std::io::stdin()),
        path => Box::new(std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?),
    };
    let mut bytes = Vec::new();
    input
        .take(MAX_REQUEST_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let batch = parse_request(&bytes).map_err(|e| e.to_string())?;
    let mut engine = Engine::load(
        &PathBuf::from(o.text("model")?),
        &PathBuf::from(o.text("tokenizer")?),
        device(o)?,
    )
    .map_err(|e| e.to_string())?;
    engine.max_context = o.get("max-context", 512)?;
    engine.clip = o.get("clip", 5.0)?;
    let result = forecast_batch(&engine, &batch).map_err(|e| e.to_string())?;
    let json = serde_json::to_vec(&result).map_err(|e| e.to_string())?;
    if json.len() > MAX_RESPONSE_BYTES {
        return Err("JSON response exceeds 128 MiB".into());
    }
    match o.values.get("out") {
        Some(path) => std::fs::write(path, &json).map_err(|e| format!("{path}: {e}"))?,
        None => {
            use std::io::Write;
            std::io::stdout()
                .write_all(&json)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        return Err("missing command".into());
    };
    let options = Options::parse(&args[1..])?;
    match command.as_str() {
        "forecast" => forecast(&options),
        "forecast-json" => forecast_json(&options),
        "bench" => bench(&options),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_flags_validate_before_model_loading() {
        for value in ["", "NaN", "inf", "-0.1", "1.1", "0.1,,0.9"] {
            let o = Options::parse(&["--quantiles".into(), value.into()]).unwrap();
            assert!(quantile_levels(&o).is_err());
        }
        let o = Options::parse(&["--quantiles-repaired".into()]).unwrap();
        assert!(quantile_levels(&o).is_err());
    }

    #[test]
    fn forecast_json_refuses_timeframe_before_reading_the_request() {
        let o = Options::parse(&[
            "--timeframe".into(),
            "H1".into(),
            "--request".into(),
            "/nonexistent/request.json".into(),
        ])
        .unwrap();
        assert!(forecast_json(&o).unwrap_err().contains("--timeframe"));
    }

    #[test]
    fn quantile_csv_defaults_to_raw_and_keeps_mean_output() {
        let out = ForecastOutput {
            sample_count: 2,
            pred_len: 1,
            raw: vec![0.0; 12],
            repaired: vec![2.0; 12],
            s1_tokens: vec![],
            s2_tokens: vec![],
            normalization: kronos_engine::Normalization {
                mean: [0.0; 6],
                std: [1.0; 6],
            },
        };
        let raw = forecast_csv(&out, &[0], ClockKind::Utc, Some(&[0.1, 0.9]), false).unwrap();
        assert!(raw.starts_with("quantile,timestamps,open,high,low,close,volume,amount\n"));
        assert!(raw.contains("0.1,1970-01-01 00:00:00Z,0,0,0,0,0,0\n"));
        let repaired = forecast_csv(&out, &[0], ClockKind::Naive, Some(&[0.5]), true).unwrap();
        assert!(repaired.contains("0.5,1970-01-01 00:00:00,2,2,2,2,2,2\n"));
        let mean = forecast_csv(&out, &[0], ClockKind::Naive, None, false).unwrap();
        assert!(!mean.contains("quantile"));
        assert!(mean.contains("1970-01-01 00:00:00,2,2,2,2,2,2\n"));
    }

    #[test]
    fn csv_requires_one_clock_kind_and_preserves_utc_output() {
        let header = "timestamp,open,high,low,close\n";
        for (first, second, expected) in [
            (
                "2024-01-01T00:00:00Z",
                "2024-01-01T00:01:00+00:00",
                ClockKind::Utc,
            ),
            (
                "2024-01-01 00:00:00",
                "2024-01-01 00:01:00",
                ClockKind::Naive,
            ),
        ] {
            let csv = format!("{header}{first},1,2,0,1\n{second},1,2,0,1\n");
            let table = parse_csv(&csv, "fixture").unwrap();
            assert_eq!(table.clock_kind, expected);
            let emitted = format_wall(table.wall_seconds[0], table.clock_kind);
            assert_eq!(parse_timestamp(&emitted).unwrap().clock_kind, expected);
        }
        let csv = format!("{header}2024-01-01T00:00:00Z,1,2,0,1\n2024-01-01T00:01:00,1,2,0,1\n");
        assert!(parse_csv(&csv, "fixture")
            .err()
            .unwrap()
            .contains("cannot mix"));
    }

    #[test]
    fn csv_rejects_invalid_or_lossy_timestamps() {
        for text in [
            "2024-02-30",
            "2024-01-01T00:00:00+07:00",
            "2024-01-01T00:00:00.1",
        ] {
            let csv = format!("timestamp,open,high,low,close\n{text},1,2,0,1\n");
            assert!(parse_csv(&csv, "fixture")
                .err()
                .unwrap()
                .contains("bad timestamp"));
        }
    }

    #[test]
    fn generator_and_chunk_size_flags_validate_before_model_loading() {
        let empty = Options::parse(&[]).unwrap();
        assert!(matches!(
            generator(&empty),
            Ok(GeneratorKind::NativeSplitmix64InverseCdf)
        ));
        assert_eq!(chunk_size(&empty).unwrap(), None);

        for (raw, is_torch) in [
            ("splitmix64", false),
            ("torch-multinomial", true),
            ("torch_multinomial", true),
        ] {
            let o = Options::parse(&["--generator".into(), raw.into()]).unwrap();
            let parsed = generator(&o).unwrap();
            assert_eq!(matches!(parsed, GeneratorKind::TorchMultinomial), is_torch);
        }

        for bad in ["", "unknown", "SPLITMIX64", "mersenne"] {
            let o = Options::parse(&[
                "--generator".into(),
                bad.into(),
                "--model".into(),
                "/nonexistent/model".into(),
            ])
            .unwrap();
            assert!(generator(&o).is_err());
            assert!(setup(&o).err().unwrap().contains("--generator"));
        }

        for (raw, expected) in [("1", 1), ("4", 4)] {
            let o = Options::parse(&["--chunk-size".into(), raw.into()]).unwrap();
            assert_eq!(chunk_size(&o).unwrap(), Some(expected));
        }

        for bad in ["0", "-1", "abc", "", "1.5"] {
            let o = Options::parse(&[
                "--chunk-size".into(),
                bad.into(),
                "--model".into(),
                "/nonexistent/model".into(),
            ])
            .unwrap();
            assert!(chunk_size(&o).is_err());
            assert!(setup(&o).err().unwrap().contains("--chunk-size"));
        }
    }

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_tiny_fixture(tag: &str) -> (TempDir, PathBuf, PathBuf, PathBuf) {
        use serde_json::json;
        use std::path::Path;
        use tch::{Kind, Tensor};

        fn add(tensors: &mut Vec<(String, Tensor)>, name: &str, shape: &[i64]) {
            let phase = name.bytes().map(u64::from).sum::<u64>() as f64 * 0.071;
            let count = shape.iter().product::<i64>();
            let value = if name.ends_with("norm.weight")
                || name.contains(".norm1.")
                || name.contains(".norm2.")
            {
                Tensor::ones(shape, (Kind::Float, Device::Cpu))
            } else {
                ((Tensor::arange(count, (Kind::Float, Device::Cpu)) * 0.73 + phase).sin() * 0.2)
                    .view(shape)
            };
            tensors.push((name.into(), value));
        }

        fn linear(t: &mut Vec<(String, Tensor)>, name: &str, input: i64, output: i64, bias: bool) {
            add(t, &format!("{name}.weight"), &[output, input]);
            if bias {
                add(t, &format!("{name}.bias"), &[output]);
            }
        }

        fn attention(t: &mut Vec<(String, Tensor)>, name: &str, heads: i64) {
            for projection in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                linear(t, &format!("{name}.{projection}"), 16, 16, true);
            }
            let head_dim = 16 / heads;
            let frequencies: Vec<f32> = (0..head_dim / 2)
                .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32))
                .collect();
            t.push((
                format!("{name}.rotary.inv_freq"),
                Tensor::from_slice(&frequencies),
            ));
        }

        fn block(t: &mut Vec<(String, Tensor)>, name: &str, heads: i64) {
            attention(t, &format!("{name}.self_attn"), heads);
            add(t, &format!("{name}.norm1.weight"), &[16]);
            add(t, &format!("{name}.norm2.weight"), &[16]);
            linear(t, &format!("{name}.ffn.w1"), 16, 32, false);
            linear(t, &format!("{name}.ffn.w3"), 16, 32, false);
            linear(t, &format!("{name}.ffn.w2"), 32, 16, false);
        }

        fn save(dir: &Path, config: serde_json::Value, tensors: &[(String, Tensor)]) {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
            Tensor::write_safetensors(tensors, dir.join("model.safetensors")).unwrap();
        }

        tch::set_num_threads(1);
        let root =
            std::env::temp_dir().join(format!("kronos-cli-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model = root.join("model");
        let tokenizer = root.join("tokenizer");
        let csv = root.join("bars.csv");

        let mut t = Vec::new();
        add(&mut t, "embedding.emb_s1.weight", &[4, 16]);
        add(&mut t, "embedding.emb_s2.weight", &[4, 16]);
        linear(&mut t, "embedding.fusion_proj", 32, 16, true);
        for (name, rows) in [
            ("minute", 60),
            ("hour", 24),
            ("weekday", 7),
            ("day", 32),
            ("month", 13),
        ] {
            add(
                &mut t,
                &format!("time_emb.{name}_embed.weight"),
                &[rows, 16],
            );
        }
        block(&mut t, "transformer.0", 2);
        block(&mut t, "transformer.1", 2);
        attention(&mut t, "dep_layer.cross_attn", 4);
        add(&mut t, "norm.weight", &[16]);
        add(&mut t, "dep_layer.norm.weight", &[16]);
        linear(&mut t, "head.proj_s1", 16, 4, true);
        linear(&mut t, "head.proj_s2", 16, 4, true);
        save(
            &model,
            json!({"s1_bits":2,"s2_bits":2,"n_layers":2,"d_model":16,
                "n_heads":2,"ff_dim":32,"learn_te":true}),
            &t,
        );

        t.clear();
        for (name, input, output) in [
            ("embed", 6, 16),
            ("head", 16, 6),
            ("quant_embed", 16, 4),
            ("post_quant_embed", 4, 16),
            ("post_quant_embed_pre", 2, 16),
        ] {
            linear(&mut t, name, input, output, true);
        }
        block(&mut t, "encoder.0", 4);
        block(&mut t, "decoder.0", 4);
        t.push((
            "tokenizer.bsq.basis".into(),
            Tensor::from_slice(&[1i64, 2, 4, 8]),
        ));
        t.push((
            "tokenizer.bsq.group_basis".into(),
            Tensor::from_slice(&[1i64, 2]),
        ));
        save(
            &tokenizer,
            json!({"d_in":6,"d_model":16,"n_heads":4,"ff_dim":32,
                "n_enc_layers":2,"n_dec_layers":2,"s1_bits":2,"s2_bits":2,"group_size":2}),
            &t,
        );

        std::fs::write(
            &csv,
            "timestamps,open,high,low,close,volume,amount\n\
             2024-01-01T00:00:00Z,100,102,99,101,10,1005\n\
             2024-01-01T01:00:00Z,101,103,100,102,12,1218\n\
             2024-01-01T02:00:00Z,102,104,101,103,11,1127.5\n\
             2024-01-01T03:00:00Z,103,105,102,104,15,1552.5\n\
             2024-01-01T04:00:00Z,104,106,103,105,14,1463\n\
             2024-01-01T05:00:00Z,105,107,104,106,13,1371.5\n",
        )
        .unwrap();

        (TempDir(root), model, tokenizer, csv)
    }

    #[test]
    fn forecast_and_bench_support_torch_multinomial_and_chunk_size() {
        let (tmp, model, tokenizer, csv) = write_tiny_fixture("torch-chunked");
        let out_chunked = tmp.0.join("mean-chunked.csv");
        let paths_chunked = tmp.0.join("paths-chunked.csv");
        let out_quantiles = tmp.0.join("quantiles-chunked.csv");
        let out_single_chunk = tmp.0.join("mean-single-chunk.csv");
        let out_unchunked = tmp.0.join("mean-unchunked.csv");

        let base_args = |extra: &[&str]| -> Vec<String> {
            let mut args = vec![
                "--model".to_string(),
                model.to_string_lossy().into_owned(),
                "--tokenizer".to_string(),
                tokenizer.to_string_lossy().into_owned(),
                "--data".to_string(),
                csv.to_string_lossy().into_owned(),
                "--history-rows".to_string(),
                "4".to_string(),
                "--pred-len".to_string(),
                "2".to_string(),
                "--max-context".to_string(),
                "8".to_string(),
                "--device".to_string(),
                "cpu".to_string(),
                "--seed".to_string(),
                "7".to_string(),
                "--generator".to_string(),
                "torch-multinomial".to_string(),
            ];
            args.extend(extra.iter().map(|s| (*s).to_string()));
            args
        };

        let chunked_opts = Options::parse(&base_args(&[
            "--samples",
            "4",
            "--chunk-size",
            "2",
            "--out",
            &out_chunked.to_string_lossy(),
            "--paths-out",
            &paths_chunked.to_string_lossy(),
        ]))
        .unwrap();
        forecast(&chunked_opts).unwrap();

        let mean_text = std::fs::read_to_string(&out_chunked).unwrap();
        assert_eq!(mean_text.lines().count(), 3);
        let paths_text = std::fs::read_to_string(&paths_chunked).unwrap();
        assert_eq!(paths_text.lines().count(), 1 + 4 * 2);

        // Compare CLI chunked output directly against Engine::visit_chunks.
        let s = setup(&chunked_opts).unwrap();
        let mut expected_raw = Vec::new();
        let mut expected_repaired = Vec::new();
        let mut norm = None;
        s.engine
            .visit_chunks(
                &s.series,
                &s.request,
                InferenceOptions::default(),
                Seeded(GeneratorKind::TorchMultinomial, 7),
                2,
                |_, out| {
                    norm = Some(out.normalization);
                    expected_raw.extend_from_slice(&out.raw);
                    expected_repaired.extend_from_slice(&out.repaired);
                    Ok(())
                },
            )
            .unwrap();
        let combined = ForecastOutput {
            sample_count: 4,
            pred_len: 2,
            raw: expected_raw,
            repaired: expected_repaired,
            s1_tokens: Vec::new(),
            s2_tokens: Vec::new(),
            normalization: norm.unwrap(),
        };
        let expected_mean_csv = forecast_csv(
            &combined,
            &s.request.future_wall_seconds,
            s.clock_kind,
            None,
            false,
        )
        .unwrap();
        assert_eq!(mean_text, expected_mean_csv);

        // Quantiles across streamed chunks match quantiles over the combined paths.
        let quantile_opts = Options::parse(&base_args(&[
            "--samples",
            "4",
            "--chunk-size",
            "2",
            "--quantiles",
            "0.1,0.5,0.9",
            "--out",
            &out_quantiles.to_string_lossy(),
        ]))
        .unwrap();
        forecast(&quantile_opts).unwrap();
        let expected_quantile_csv = forecast_csv(
            &combined,
            &s.request.future_wall_seconds,
            s.clock_kind,
            Some(&[0.1, 0.5, 0.9]),
            false,
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&out_quantiles).unwrap(),
            expected_quantile_csv
        );

        // A single fitting chunk keeps the request seed unchanged vs omitting --chunk-size.
        let single_chunk_opts = Options::parse(&base_args(&[
            "--samples",
            "2",
            "--chunk-size",
            "2",
            "--out",
            &out_single_chunk.to_string_lossy(),
        ]))
        .unwrap();
        let unchunked_opts = Options::parse(&base_args(&[
            "--samples",
            "2",
            "--out",
            &out_unchunked.to_string_lossy(),
        ]))
        .unwrap();
        forecast(&single_chunk_opts).unwrap();
        forecast(&unchunked_opts).unwrap();
        assert_eq!(
            std::fs::read_to_string(&out_single_chunk).unwrap(),
            std::fs::read_to_string(&out_unchunked).unwrap()
        );

        // Bench runs with both --generator torch-multinomial and --chunk-size.
        let bench_opts = Options::parse(&base_args(&[
            "--samples",
            "4",
            "--chunk-size",
            "2",
            "--warmup",
            "0",
            "--reps",
            "1",
        ]))
        .unwrap();
        bench(&bench_opts).unwrap();
    }
}
