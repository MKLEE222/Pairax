use pairax_bpe::{PairaxScratch, PairaxTokenizer};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyList};
use std::{path::PathBuf, sync::Mutex};

struct State {
    model: PairaxTokenizer,
    scratch: PairaxScratch,
    ids: Vec<u32>,
}

#[pyclass(frozen)]
struct Encoder {
    state: Mutex<Option<State>>,
}

impl Encoder {
    fn run(&self, text: &str, reset: bool) -> PyResult<Vec<u32>> {
        let mut guard = self.state.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let State { model, scratch, ids } = guard.as_mut().ok_or_else(|| PyRuntimeError::new_err("closed"))?;
        if reset {
            model.encode_reset(text.as_bytes(), ids, scratch);
        } else {
            model.encode_warm(text.as_bytes(), ids, scratch);
        }
        Ok(ids.clone())
    }
}

#[pymethods]
impl Encoder {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        let model = PairaxTokenizer::try_load_cached(&path, path.with_extension("json.pairax"))
            .map_err(PyRuntimeError::new_err)?;
        if model.requires_nfc() {
            return Err(PyRuntimeError::new_err("NFC models unsupported in this experiment"));
        }
        let state = State { scratch: model.new_scratch(), model, ids: Vec::new() };
        Ok(Self { state: Mutex::new(Some(state)) })
    }

    #[pyo3(signature=(text, *, reset=true))]
    fn encode<'py>(&self, py: Python<'py>, text: &str, reset: bool) -> PyResult<Bound<'py, PyList>> {
        let ids = if text.len() <= 256 {
            self.run(text, reset)?
        } else {
            py.allow_threads(|| self.run(text, reset))?
        };
        PyList::new(py, ids)
    }

    fn close(&self) -> PyResult<()> {
        self.state.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?.take();
        Ok(())
    }
}

#[pymodule]
fn _pairax_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Encoder>()
}
