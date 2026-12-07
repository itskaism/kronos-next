//! `kronos-rs`: forecast a CSV of bars with kronos-engine, or time a repeated forecast.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use kronos_engine::calendar::{civil_from_days, parse_timestamp, ClockKind};
use kronos_engine::forecast::COLUMNS;
use kronos_engine::{
    Engine, ForecastRequest, InferenceOptions, SamplingParams, Series, SplitMix64,
};
use tch::Device;

const USAGE: &str = "\
usage:
  kronos-rs forecast --model DIR --tokenizer DIR --data CSV [options] [--out CSV] [--paths-out CSV]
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
  --seed S           seed of the SplitMix64 uniform stream (default: random)
  --max-context N    (default 512)
  --timeframe NAME   exact supported name, required only by a conditioned checkpoint
  --step-seconds S   spacing of forecast timestamps beyond the file (default: last spacing)
  --device D         auto, cpu or cuda (default auto)
  --use-cache        append-only KV cache until the window slides (default off, as in Python)";

/// Options without a value.
const SWITCHES: [&str; 1] = ["use-cache"];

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
    clock_kind: ClockKind,
    timeframe: Option<String>,
}

fn setup(o: &Options) -> Result<Setup, String> {
    let device = match o.get("device", "auto".to_string())?.as_str() {
        "auto" => Device::cuda_if_available(),
        "cpu" => Device::Cpu,
        "cuda" if tch::Cuda::is_available() => Device::Cuda(0),
        "cuda" => return Err("CUDA is not available to libtorch".into()),
        other => return Err(format!("unknown device {other}")),
    };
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
        clock_kind: table.clock_kind,
        timeframe,
    })
}

fn forecast(o: &Options) -> Result<(), String> {
    let s = setup(o)?;
    let output = s
        .engine
        .forecast_with_options(
            &s.series,
            &s.request,
            &mut SplitMix64::new(s.seed),
            InferenceOptions {
                timeframe: s.timeframe.as_deref(),
            },
        )
        .map_err(|e| e.to_string())?;
    let mut csv = format!("timestamps,{}\n", COLUMNS.join(","));
    for (row, &t) in output
        .mean()
        .chunks_exact(6)
        .zip(&s.request.future_wall_seconds)
    {
        let cells: Vec<String> = row.iter().map(f32::to_string).collect();
        csv.push_str(&format!(
            "{},{}\n",
            format_wall(t, s.clock_kind),
            cells.join(",")
        ));
    }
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
        s.engine
            .forecast_with_options(
                &s.series,
                &s.request,
                &mut SplitMix64::new(s.seed),
                InferenceOptions {
                    timeframe: s.timeframe.as_deref(),
                },
            )
            .map_err(|e| e.to_string())?;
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
    println!(
        "{{\"engine\":\"kronos-engine (Rust, tch)\",\"device\":\"{device:?}\",\"torch_threads\":{},\
         \"history\":{},\"pred_len\":{},\"samples\":{},\"T\":{},\"top_k\":{},\"top_p\":{},\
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

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        return Err("missing command".into());
    };
    let options = Options::parse(&args[1..])?;
    match command.as_str() {
        "forecast" => forecast(&options),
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
}
