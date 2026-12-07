//! Deterministic real tensor checkpoints for native offline tests, never production weights.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use tch::{Device, Kind, Tensor};

use crate::Engine;

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

fn add(tensors: &mut Vec<(String, Tensor)>, name: &str, shape: &[i64]) {
    let phase = name.bytes().map(u64::from).sum::<u64>() as f64 * 0.071;
    let count = shape.iter().product::<i64>();
    let value =
        if name.ends_with("norm.weight") || name.contains(".norm1.") || name.contains(".norm2.") {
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

pub(crate) fn tiny_engine() -> Engine {
    tiny_engine_with_timeframes(&[], None).unwrap()
}

pub(crate) fn tiny_engine_with_timeframes(
    timeframes: &[&str],
    embedding_rows: Option<i64>,
) -> crate::Result<Engine> {
    tch::set_num_threads(1);
    let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("kronos-native-test-{}-{id}", std::process::id()));
    let model = root.join("model");
    let tokenizer = root.join("tokenizer");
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
    // Different trunk and dependency head dimensions catch incorrectly shared RoPE tables.
    block(&mut t, "transformer.0", 2);
    block(&mut t, "transformer.1", 2);
    attention(&mut t, "dep_layer.cross_attn", 4);
    add(&mut t, "norm.weight", &[16]);
    add(&mut t, "dep_layer.norm.weight", &[16]);
    linear(&mut t, "head.proj_s1", 16, 4, true);
    linear(&mut t, "head.proj_s2", 16, 4, true);
    if !timeframes.is_empty() {
        add(
            &mut t,
            "timeframe_embedding.weight",
            &[embedding_rows.unwrap_or(9), 16],
        );
    }
    save(
        &model,
        json!({"s1_bits":2,"s2_bits":2,"n_layers":2,"d_model":16,
            "n_heads":2,"ff_dim":32,"learn_te":true,"timeframes":timeframes}),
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
    let loaded = Engine::load(&model, &tokenizer, Device::Cpu);
    std::fs::remove_dir_all(root).unwrap();
    loaded.map(|mut engine| {
        engine.max_context = 8;
        engine
    })
}
