use pairax_bpe::{cpu_info, scan, PatternKind, PairaxScratch, PairaxTokenizer};

#[test]
fn cpu_info_is_sane() {
    let info = cpu_info();
    // On strict x86-64-v3 builds, AVX-512 must not be compiled in.
    if info.avx2_compiled && !cfg!(target_feature = "avx512f") {
        assert!(!info.avx512_compiled);
    }
}

#[test]
fn scratch_reset_advances_epoch() {
    let mut s = PairaxScratch::new();
    let e0 = s.epoch;
    s.reset();
    let e1 = s.epoch;
    assert_ne!(e0, e1);
}

#[test]
fn is_single_piece_sanity() {
    assert!(scan::is_single_piece(PatternKind::Cl100k, b"hello"));
    assert!(scan::is_single_piece(PatternKind::O200k, b"hello"));
    assert!(!scan::is_single_piece(PatternKind::Cl100k, b"hello world"));
    assert!(!scan::is_single_piece(PatternKind::O200k, b""));
}

#[test]
#[ignore = "requires both local models"]
fn model_roundtrip() {
    for var in ["PAIRAX_CL100K_JSON", "PAIRAX_O200K_JSON"] {
        let path = std::env::var(var).expect("both PAIRAX model variables required");
        let tok = PairaxTokenizer::load(&path);
        let mut scr = tok.new_scratch();
        let mut a = Vec::new();
        let mut b = Vec::new();
        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"Hello, world! Don't stop 'til it's verified.",
            "note: n'est plus suivi à présent — échec über für niño ß ÷ ×".as_bytes(),
            "中文、日本語、한국어、العربية、Русский 🚀".as_bytes(),
            b"\xff\xfe\x80\xc3\xc3\xb7",
        ];
        for c in cases {
            tok.encode_reset(c, &mut a, &mut scr);
            tok.encode_warm(c, &mut b, &mut scr);
            assert_eq!(a, b, "reset vs warm mismatch for {var}");
        }
    }
}
