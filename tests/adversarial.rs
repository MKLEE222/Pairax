use pairax_bpe::PairaxTokenizer;

fn with_models(f: impl Fn(&str, &PairaxTokenizer)) {
    for var in ["PAIRAX_CL100K_JSON", "PAIRAX_O200K_JSON"] {
        let path = std::env::var(var).expect("both PAIRAX model variables required");
        let tok = PairaxTokenizer::load(&path);
        f(var, &tok);
    }
}

#[test]
#[ignore = "requires both local models"]
fn adversarial_lengths_and_scripts() {
    with_models(|name, tok| {
        let mut scr = tok.new_scratch();
        let mut a = Vec::new();
        let mut b = Vec::new();

        // All 256 single byte values (including invalid UTF-8 and control chars)
        for byte in 0u8..=255 {
            let input = [byte];
            let nr = tok.encode_reset(&input, &mut a, &mut scr);
            let nw = tok.encode_warm(&input, &mut b, &mut scr);
            assert_eq!(nr, a.len(), "{name} byte {byte:#04x}");
            assert_eq!(nw, b.len(), "{name} byte {byte:#04x}");
            assert_eq!(a, b, "{name} single byte mismatch {byte:#04x}");
        }

        // Targeted edge cases: 0xC3 Latin-1 lowercase, ÷ (0xB7), ×, invalid 0xC3, apostrophes, ZWJ emoji, RTL, CJK
        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"abc",
            b"abcd",
            b"abcdefg",
            b"abcdefgh",
            b"abcdefghijklmno",
            b"abcdefghijklmnop",
            b"it's don't I'm I'd we're you've they'll 'foo' n'est l'objet d'azur",
            "àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿß ÷ × éA Aé é's".as_bytes(),
            b"\xc3\xc3\xc3\x9f\xc3\xb7\xc3\xbf\xc3\x80\xc3\x9e\xc2\xa0\xc2\xbf",
            "👩‍💻👨‍👩‍👧‍👦🚀✨".as_bytes(),
            "中文日本語한국어 العربية Русский Tiếng Việt".as_bytes(),
            b"2012-01-01,0.0,12.8,5.0,4.7,drizzle\n2012-01-02,10.9,10.6,2.8,4.5,rain\n",
            b"                                                                ",
        ];
        for (i, c) in cases.iter().enumerate() {
            tok.encode_reset(c, &mut a, &mut scr);
            tok.encode_warm(c, &mut b, &mut scr);
            assert_eq!(a, b, "{name} edge case {i}");
        }

        // 128 KiB single long piece stress test
        let long_piece = vec![b'a'; 131_072];
        tok.encode_reset(&long_piece, &mut a, &mut scr);
        tok.encode_warm(&long_piece, &mut b, &mut scr);
        assert_eq!(a, b, "{name} 128 KiB long piece mismatch");
        assert!(!a.is_empty());
    });
}

#[test]
#[ignore = "requires both local models"]
fn adversarial_same_epoch_arena_full_50k() {
    with_models(|name, tok| {
        let mut scr_warm = tok.new_scratch();
        let mut scr_ref = tok.new_scratch();
        let mut got = Vec::new();
        let mut ref_ids = Vec::new();
        scr_warm.reset();

        // 50,000 distinct 7-byte lowercase strings in the SAME epoch to overflow memo47/arena
        let mut inputs = Vec::with_capacity(50_000);
        for i in 0u32..50_000 {
            let mut s = [b'a'; 7];
            let mut x = i;
            for k in (0..7).rev() {
                s[k] = b'a' + ((x % 26) as u8);
                x /= 26;
            }
            inputs.push(s);
        }
        for s in &inputs {
            tok.encode_warm(s, &mut got, &mut scr_warm);
        }
        // Re-query every 17th entry under the SAME epoch and compare against fresh reset
        for s in inputs.iter().step_by(17) {
            tok.encode_warm(s, &mut got, &mut scr_warm);
            tok.encode_reset(s, &mut ref_ids, &mut scr_ref);
            assert_eq!(got, ref_ids, "{name} stale memo hit on {:?}", std::str::from_utf8(s));
        }
    });
}

#[test]
#[ignore = "requires both local models"]
fn adversarial_epoch_wraparound() {
    with_models(|name, tok| {
        let mut scr = tok.new_scratch();
        let mut ref_scr = tok.new_scratch();
        let mut got = Vec::new();
        let mut expected = Vec::new();

        // Jump right before epoch wrap threshold (1 << 27)
        scr.epoch = (1u32 << 27) - 2;
        let sample = b"wraparound_test_token_1234567890_integrity_check";
        tok.encode_warm(sample, &mut got, &mut scr);
        tok.encode_reset(sample, &mut expected, &mut ref_scr);
        assert_eq!(got, expected, "{name} pre-wrap mismatch");

        for _ in 0..4 {
            tok.encode_reset(sample, &mut got, &mut scr);
            assert_eq!(got, expected, "{name} post-wrap mismatch");
        }
        assert!(scr.epoch < (1u32 << 27) && scr.epoch >= 1);
    });
}
