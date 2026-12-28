use pairax_bpe::{CacheStatus, PairaxTokenizer as Tokenizer};
use std::{env, fs, io::Write};

#[test]
fn handles_are_shareable() {
    fn check<T: Send + Sync + Clone>() {}
    check::<Tokenizer>();
}

#[test]
#[ignore = "requires both local models"]
fn cache_lifecycle() {
    let dir = env::temp_dir().join(format!("pairax-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let json = dir.join("模型.json");
    let cache = dir.join("model.pairax");
    for name in ["PAIRAX_CL100K_JSON", "PAIRAX_O200K_JSON"] {
        fs::copy(env::var(name).unwrap(), &json).unwrap();
        assert!(Tokenizer::open_report(&json, &json).is_err());
        let (base, status) = Tokenizer::open_report(&json, &cache).unwrap();
        assert!(matches!(status, CacheStatus::Built { .. }));
        let (mapped, status) = Tokenizer::open_report(&json, &cache).unwrap();
        assert!(matches!(status, CacheStatus::Mapped));
        let worker = mapped.clone();
        assert!(std::sync::Arc::ptr_eq(&mapped.model, &worker.model));
        drop(mapped);
        let encode = |tok: Tokenizer| {
            let mut ids = vec![];
            tok.encode_reset("integrity!42 路径规格".as_bytes(), &mut ids, &mut tok.new_scratch());
            ids
        };
        let task = std::thread::spawn(move || encode(worker));
        assert_eq!(encode(base), task.join().unwrap());
        fs::OpenOptions::new().append(true).open(&json).unwrap().write_all(b" ").unwrap();
        assert!(matches!(Tokenizer::open_report(&json, &cache).unwrap().1, CacheStatus::Built { .. }));
        fs::write(&cache, b"PRISM001").unwrap();
        assert!(Tokenizer::try_load_cache(&cache).is_err());
        assert!(matches!(Tokenizer::open_report(&json, &cache).unwrap().1, CacheStatus::Built { .. }));
        assert!(matches!(Tokenizer::open_report(&json, json.join("bad")).unwrap().1, CacheStatus::MemoryOnly { .. }));
        fs::remove_file(&cache).unwrap();
    }
    fs::remove_file(json).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
#[ignore = "requires both local models"]
fn ordered_batches() {
    for key in ["PAIRAX_CL100K_JSON", "PAIRAX_O200K_JSON"] {
        let tok = Tokenizer::load(env::var(key).unwrap());
        let mut s = tok.new_scratch();
        let mut out = [0; 5];
        let mut offsets = [0; 5];
        let mut expected = Vec::new();
        tok.encode_reset(b"abc", &mut expected, &mut s);
        let mut second = Vec::new();
        tok.encode_reset(b"42", &mut second, &mut s);
        let mid = expected.len();
        expected.extend(second);
        for w in [1, 2, 4] {
            let used = tok.encode_batch_into(b"abc42", &[0, 0, 3, 5, 5], &mut out,
                &mut offsets, &mut s, w, true).unwrap();
            assert_eq!(&out[..used], &expected);
            assert_eq!(offsets, [0, 0, mid, used, used]);
        }
        assert!(tok.encode_batch_into(b"abc42", &[0, 3, 2, 5, 5], &mut out,
            &mut offsets, &mut s, 1, true).is_err());
        assert!(tok.encode_batch_into(b"abc42", &[0, 0, 3, 5, 5], &mut out[..4],
            &mut offsets, &mut s, 1, true).is_err());
    }
}

#[test]
#[ignore = "requires both local models"]
fn pool_reuses_lanes() {
    for name in ["PAIRAX_CL100K_JSON", "PAIRAX_O200K_JSON"] {
        let tok = Tokenizer::load(env::var(name).unwrap());
        let mut pool = tok.pool(4).unwrap();
        let mut scratch = tok.new_scratch();
        let mut tmp = vec![];
        for n in [0, 1, 3000, 3, 2000] {
            let doc = "Hello, 路径规格!".repeat(6);
            let bytes = doc.repeat(n);
            let mut cuts = vec![0];
            let mut expected = vec![];
            let mut ends = vec![0];
            tok.encode_reset(doc.as_bytes(), &mut tmp, &mut scratch);
            for i in 1..=n {
                expected.extend_from_slice(&tmp);
                cuts.extend([i*doc.len(); 2]);
                ends.extend([expected.len(); 2]);
            }
            let mut ids = vec![0; bytes.len()];
            let mut pos = vec![0; cuts.len()];
            let used = pool.encode_batch_into(bytes.as_bytes(), &cuts, &mut ids, &mut pos).unwrap();
            assert_eq!(&ids[..used], &expected);
            assert_eq!(pos, ends);
        }
    }
}

#[test]
#[ignore = "requires local model"]
fn packed_validation() {
    let mut pool = Tokenizer::load(env::var("PAIRAX_CL100K_JSON").unwrap()).pool(2).unwrap();
    let mut ids = [11; 3];
    let mut pos = [22; 3];
    for cuts in [[0,1,3], [0,4,3], [0,3,0], [1,3,3]] {
        assert!(pool.encode_packed_into("中".as_bytes(), &cuts, &mut ids, &mut pos).is_err());
    }
    assert!(pool.encode_packed_into(&[255], &[0,1,1], &mut ids, &mut pos).is_err());
    assert!(pool.encode_packed_into(b"abc", &[0,0,3], &mut ids[..2], &mut pos).is_err());
    assert_eq!(ids, [11; 3]);
    assert_eq!(pos, [22; 3]);
    let used = pool.encode_packed_into(b"abc", &[0,0,3], &mut ids, &mut pos).unwrap();
    assert_eq!(pos, [0,0,used]);
}

#[test]
#[ignore = "requires both local models"]
fn repeated_documents() {
    for key in ["PAIRAX_CL100K_JSON","PAIRAX_O200K_JSON"] {
        let tok=Tokenizer::load(env::var(key).unwrap());
        let mut cache=pairax_bpe::DocumentCache::new(&tok, 16384);
        let mut scratch=tok.new_scratch();
        let mut out=vec![];
        let mut gold=vec![];
        for i in 0..300 {
            let mut x=vec![b'a';4097];
            x[20+i]=b'b';
            tok.encode_reset(&x,&mut gold,&mut scratch);
            cache.encode(&x,&mut out);
            assert_eq!(out,gold);
            assert_eq!(cache.hits(),i);
            cache.encode(&x.clone(),&mut out);
            assert_eq!(out,gold);
            assert_eq!(cache.hits(),i+1);
            assert!(cache.payload_bytes()<=16384);
        }
        cache.clear();
        assert_eq!(cache.payload_bytes(),0);
        assert_eq!(cache.hits(),0);
    }
}

#[test]
#[ignore = "requires both local models"]
fn admission_lifecycle() {
    for key in ["PAIRAX_CL100K_JSON","PAIRAX_O200K_JSON"] {
        let tok=Tokenizer::load(env::var(key).unwrap());
        let mut cache=pairax_bpe::DocumentCache::deferred(&tok, 32768);
        let mut scratch=tok.new_scratch();
        let mut out=vec![];
        let mut gold=vec![];
        for len in [64,127,128,129,255,256,257,4097] {
            cache.clear();
            let mut x=vec![b'a';len];
            for k in 0..3 {
                tok.encode_reset(&x,&mut gold,&mut scratch);
                cache.encode(&x,&mut out);
                assert_eq!(out,gold);
                assert_eq!(cache.admissions(),usize::from(k>=1));
                assert_eq!(cache.hits(),usize::from(k==2));
            }
            x[20]=b'b';
            tok.encode_reset(&x,&mut gold,&mut scratch);
            cache.encode(&x,&mut out);
            assert_eq!(out,gold);
            assert_eq!(cache.hits(),1);
        }
        cache.clear();
        assert_eq!(cache.admissions(),0);
        assert_eq!(cache.payload_bytes(),0);
    }
}
