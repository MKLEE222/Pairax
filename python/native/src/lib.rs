use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyList};

type Encode = unsafe extern "C" fn(
    usize, usize, *const u8, usize, *mut u32, usize,
) -> isize;

// Private C ABI adapter. The Python owner keeps the library and both handles
// alive and holds the workspace lock through this call, even without the GIL.
#[pyfunction]
fn encode<'py>(
    py: Python<'py>, address: usize, model: usize, scratch: usize, text: &str,
) -> PyResult<Bound<'py, PyList>> {
    if address == 0 || model == 0 || scratch == 0 {
        return Err(PyRuntimeError::new_err("closed encoder"));
    }
    if text.is_empty() {
        return Ok(PyList::empty(py));
    }
    let call = |buf: &mut [u32]| {
        // The selected reset/warm exports have the same signature on x64.
        let f: Encode = unsafe { std::mem::transmute(address) };
        unsafe { f(model, scratch, text.as_ptr(), text.len(), buf.as_mut_ptr(), buf.len()) }
    };
    let mut stack = [0u32; 256];
    let mut heap;
    let (ids, n) = if text.len() <= stack.len() {
        let n = call(&mut stack);
        (&stack[..], n)
    } else {
        heap = vec![0u32; text.len()];
        let n = py.allow_threads(|| call(&mut heap));
        (&heap[..], n)
    };
    let used = ids.get(..n as usize)
        .ok_or_else(|| PyRuntimeError::new_err(format!("invalid encode result {n}")))?;
    PyList::new(py, used.iter().copied())
}

#[pymodule]
fn _adaptive(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode, m)?)
}
