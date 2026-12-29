use pairax_bpe::{CacheStatus, PairaxPool, PairaxScratch, PairaxTokenizer, PatternKind};
use pyo3::{prelude::*, exceptions::PyRuntimeError, types::{PyBytes, PyList}};
use std::{path::PathBuf, sync::Mutex};

fn err(s: impl ToString) -> PyErr { PyRuntimeError::new_err(s.to_string()) }

struct State {
    model: PairaxTokenizer,
    scratch: PairaxScratch,
    ids: Vec<u32>,
}

#[pyclass(frozen)]
struct Encoder {
    state: Mutex<Option<State>>,
}

type Batch<'py> = (Bound<'py, PyBytes>, Bound<'py, PyBytes>);

// These vectors contain initialized primitive integers without padding.
// Copy their native-endian representation while the source is still live.
fn pack_bytes<'py>(py: Python<'py>, ids: &[u32], pos: &[usize]) -> Batch<'py> {
    unsafe {
        let a = std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), std::mem::size_of_val(ids));
        let b = std::slice::from_raw_parts(pos.as_ptr().cast::<u8>(), std::mem::size_of_val(pos));
        (PyBytes::new(py, a), PyBytes::new(py, b))
    }
}

impl Encoder {
    fn wrap(model: PairaxTokenizer) -> Self {
        let state = State { scratch: model.new_scratch(), model, ids: Vec::new() };
        Self { state: Mutex::new(Some(state)) }
    }

    // Never acquire the GIL while holding this mutex. Only native work runs here.
    fn access<T>(&self, f: impl FnOnce(&mut State) -> PyResult<T>) -> PyResult<T> {
        let mut guard = self.state.lock().map_err(|_| err("workspace poisoned"))?;
        f(guard.as_mut().ok_or_else(|| err("tokenizer closed"))?)
    }

    fn run<'py>(&self, py: Python<'py>, data: &[u8], reset: bool) -> PyResult<Bound<'py, PyList>> {
        let compute = || self.access(|s| {
            if data.is_empty() { return Ok(Vec::new()); }
            if reset {
                s.model.encode_reset(data, &mut s.ids, &mut s.scratch);
            } else {
                s.model.encode_warm(data, &mut s.ids, &mut s.scratch);
            }
            Ok(std::mem::take(&mut s.ids))
        });
        let ids = if data.len() <= 256 { compute()? } else { py.allow_threads(compute)? };
        let result = PyList::new(py, ids.iter().copied());
        // A concurrent close or another request may have replaced the workspace.
        if let Ok(mut guard) = self.state.try_lock() {
            if let Some(s) = guard.as_mut() {
                if s.ids.capacity() < ids.capacity() { s.ids = ids; }
            }
        }
        result
    }
}

#[pymethods]
impl Encoder {
    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf, cache: Option<PathBuf>, mapped: bool)
        -> PyResult<(Self, String, Option<String>)> {
        py.allow_threads(move || {
            let (model, status, error) = if mapped {
                (PairaxTokenizer::try_load_cache(path).map_err(err)?, "mapped", None)
            } else if let Some(cache) = cache {
                let (m, report) = PairaxTokenizer::open_report(path, cache).map_err(err)?;
                match report {
                    CacheStatus::Mapped => (m, "mapped", None),
                    CacheStatus::Built { .. } => (m, "built", None),
                    CacheStatus::MemoryOnly { error, .. } => (m, "memory_only", Some(error)),
                }
            } else {
                (PairaxTokenizer::try_load(path).map_err(err)?, "json", None)
            };
            Ok((Self::wrap(model), status.to_owned(), error))
        })
    }

    fn info(&self) -> PyResult<(usize, String, bool)> {
        self.access(|s| {
            let pattern = match s.model.pattern() {
                PatternKind::Cl100k => "cl100k", PatternKind::O200k => "o200k",
                PatternKind::Qwen2 => "qwen2",
            };
            Ok((s.model.vocab_size(), pattern.into(), s.model.requires_nfc()))
        })
    }

    #[pyo3(signature=(text, *, reset=true))]
    fn encode<'py>(&self, py: Python<'py>, text: &str, reset: bool) -> PyResult<Bound<'py, PyList>> {
        self.run(py, text.as_bytes(), reset)
    }

    fn raw<'py>(&self, py: Python<'py>, data: &[u8], reset: bool) -> PyResult<Bound<'py, PyList>> {
        self.run(py, data, reset)
    }

    fn into<'py>(&self, py: Python<'py>, data: &[u8], reset: bool) -> PyResult<Bound<'py, PyBytes>> {
        let ids = py.allow_threads(|| self.access(|s| {
            if reset {
                s.model.encode_reset(data, &mut s.ids, &mut s.scratch);
            } else {
                s.model.encode_warm(data, &mut s.ids, &mut s.scratch);
            }
            Ok(std::mem::take(&mut s.ids))
        }))?;
        let result = pack_bytes(py, &ids, &[]).0;
        if let Ok(mut guard) = self.state.try_lock() {
            if let Some(s) = guard.as_mut() {
                if s.ids.capacity() < ids.capacity() { s.ids = ids; }
            }
        }
        Ok(result)
    }

    fn decode<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.access(|s| Ok(s.model.decode(&ids)))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn batch<'py>(&self, py: Python<'py>, data: &[u8], cuts: Vec<usize>, workers: usize, reset: bool)
        -> PyResult<Batch<'py>> {
        let (ids, pos) = py.allow_threads(|| self.access(|s| {
            let mut ids = vec![0; data.len()];
            let mut pos = vec![0; cuts.len()];
            let n = s.model.encode_batch_into(data, &cuts, &mut ids, &mut pos,
                &mut s.scratch, workers, reset).map_err(err)?;
            ids.truncate(n);
            Ok((ids, pos))
        }))?;
        Ok(pack_bytes(py, &ids, &pos))
    }

    fn fork(&self) -> PyResult<Self> { self.access(|s| Ok(Self::wrap(s.model.clone()))) }
    fn save(&self, path: PathBuf) -> PyResult<()> {
        self.access(|s| s.model.save_cache(path).map_err(err))
    }
    fn pool(&self, workers: usize) -> PyResult<(Pool, usize)> {
        self.access(|s| {
            let pool = s.model.pool(workers).map_err(err)?;
            let actual = pool.workers();
            Ok((Pool(Mutex::new(Some(pool))), actual))
        })
    }
    fn close(&self) -> PyResult<()> {
        self.state.lock().map_err(|_| err("workspace poisoned"))?.take();
        Ok(())
    }
}

#[pyclass(frozen)]
struct Pool(Mutex<Option<PairaxPool>>);

#[pymethods]
impl Pool {
    fn batch<'py>(&self, py: Python<'py>, data: &[u8], cuts: Vec<usize>, packed: bool) -> PyResult<Batch<'py>> {
        let (ids, pos) = py.allow_threads(|| {
            let mut g = self.0.lock().map_err(|_| err("pool poisoned"))?;
            let pool = g.as_mut().ok_or_else(|| err("pool closed"))?;
            let mut ids = vec![0; data.len()];
            let mut pos = vec![0; cuts.len()];
            let n = if packed {
                pool.encode_packed_into(data, &cuts, &mut ids, &mut pos)
            } else {
                pool.encode_batch_into(data, &cuts, &mut ids, &mut pos)
            }.map_err(err)?;
            ids.truncate(n);
            Ok::<_, PyErr>((ids, pos))
        })?;
        Ok(pack_bytes(py, &ids, &pos))
    }
    fn close(&self) -> PyResult<()> {
        self.0.lock().map_err(|_| err("pool poisoned"))?.take();
        Ok(())
    }
}

#[pymodule]
fn _owned(m: &Bound<'_, PyModule>) -> PyResult<()> { m.add_class::<Encoder>() }
