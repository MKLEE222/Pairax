#define Py_LIMITED_API 0x030A0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

typedef intptr_t (*encoder)(const void *, void *, const uint8_t *, size_t,
                            uint32_t *, size_t);

/* Internal only. The binding holds the instance lock and owns the library,
   tokenizer and scratch for the entire call. No pointers survive the call. */
static PyObject *encode_short(PyObject *self, PyObject *args) {
    unsigned long long fn, tok, scratch;
    PyObject *text;
    if (!PyArg_ParseTuple(args, "KKKU", &fn, &tok, &scratch, &text))
        return NULL;
    if (!fn || !tok || !scratch)
        return PyErr_Format(PyExc_RuntimeError, "invalid encoder handle");
    Py_ssize_t size;
    const char *data = PyUnicode_AsUTF8AndSize(text, &size);
    if (!data) return NULL;
    uint32_t ids[256];
    if (size > 256) Py_RETURN_NONE;
    if (!size) return PyList_New(0);
    intptr_t n = ((encoder)(uintptr_t)fn)((const void *)(uintptr_t)tok,
        (void *)(uintptr_t)scratch, (const uint8_t *)data, (size_t)size, ids, 256);
    if (n < 0 || n > size)
        return PyErr_Format(PyExc_RuntimeError, "invalid encode result %zd", (Py_ssize_t)n);
    PyObject *out = PyList_New(n);
    if (!out) return NULL;
    for (intptr_t i = 0; i < n; ++i) {
        PyObject *id = PyLong_FromUnsignedLong(ids[i]);
        if (!id || PyList_SetItem(out, i, id) < 0) {
            Py_DECREF(out);
            return NULL;
        }
    }
    return out;
}

static PyMethodDef methods[] = {
    {"encode_short", encode_short, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_short", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__short(void) { return PyModule_Create(&module); }
