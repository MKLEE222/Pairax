use pairax_bpe::{cpu_info, PairaxTokenizer};
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    let model_path = args
        .get(1)
        .cloned()
        .or_else(|| env::var("PAIRAX_TOKENIZER_JSON").ok())
        .unwrap_or_else(|| {
            eprintln!("Usage: basic <path/to/tokenizer.json> [optional text]");
            process::exit(2);
        });

    let info = cpu_info();
    println!(
        "pairax-bpe {} | avx2_compiled={} bmi2_compiled={} avx512_compiled={} | runtime: avx2={} bmi2={} sse4.2={}",
        env!("CARGO_PKG_VERSION"),
        info.avx2_compiled,
        info.bmi2_compiled,
        info.avx512_compiled,
        info.avx2_runtime,
        info.bmi2_runtime,
        info.sse42_runtime
    );

    let tok = PairaxTokenizer::load(&model_path);
    println!("Loaded {:?} (vocab_size={})", tok.pattern(), tok.vocab_size());

    let mut scratch = tok.new_scratch();
    let mut out_reset = Vec::new();
    let mut out_warm = Vec::new();

    let samples: Vec<String> = if let Some(custom) = args.get(2) {
        vec![custom.clone()]
    } else {
        vec![
            String::new(),
            "Hello, world! It's 2026 — integrity check.".to_string(),
            "note : %s n'est plus suivi à présent. échec über für niño ß ÷ ×".to_string(),
            "日本語と中文と한국어 혼합 테스트 🚀".to_string(),
            "2012-01-01,0.0,12.8,5.0,4.7,drizzle\n".to_string(),
        ]
    };

    for (i, s) in samples.iter().enumerate() {
        let nr = tok.encode_reset(s.as_bytes(), &mut out_reset, &mut scratch);
        let nw = tok.encode_warm(s.as_bytes(), &mut out_warm, &mut scratch);
        assert_eq!(nr, out_reset.len());
        assert_eq!(nw, out_warm.len());
        assert_eq!(out_reset, out_warm, "reset vs warm mismatch on sample {i}");
        let preview: Vec<u32> = out_reset.iter().take(16).copied().collect();
        println!("sample[{i}] bytes={} tokens={} ids={:?}", s.len(), nr, preview);
    }
    println!("BASIC_OK");
}
