//! `openvital._core`: the Rust filters for the Python package.
//!
//! The Python filter modules (`openvital/filters/*.py`) keep their `cfg` and
//! `run(inp, opt, cfg)`; `run` hands the call to a `Session` here. A session is what one
//! caller (bed) carries from call to call, and lives in the caller's `cfg['state']`.

use openvital_core::api;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::{Map, Number, Value};
use std::sync::Mutex;

/// A Python request value as the JSON value the HTTP server would have parsed.
/// NaN and infinity become null (as a missing sample); numpy arrays and scalars go
/// through their `tolist()`.
fn to_value(o: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    if depth > 16 {
        return Err(PyTypeError::new_err("filter input is nested too deeply"));
    }
    if o.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = o.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if o.is_instance_of::<PyInt>() {
        return Ok(match o.extract::<i64>() {
            Ok(i) => Value::Number(i.into()),
            Err(_) => Number::from_f64(o.extract::<f64>()?).map_or(Value::Null, Value::Number),
        });
    }
    if o.is_instance_of::<PyFloat>() {
        return Ok(Number::from_f64(o.extract::<f64>()?).map_or(Value::Null, Value::Number));
    }
    if let Ok(s) = o.cast::<PyString>() {
        return Ok(Value::String(s.to_cow()?.into_owned()));
    }
    if let Ok(d) = o.cast::<PyDict>() {
        let mut m = Map::with_capacity(d.len());
        for (k, v) in d.iter() {
            m.insert(k.str()?.to_cow()?.into_owned(), to_value(&v, depth + 1)?);
        }
        return Ok(Value::Object(m));
    }
    if let Ok(l) = o.cast::<PyList>() {
        return l.iter().map(|v| to_value(&v, depth + 1)).collect::<PyResult<Vec<_>>>().map(Value::Array);
    }
    if let Ok(t) = o.cast::<PyTuple>() {
        return t.iter().map(|v| to_value(&v, depth + 1)).collect::<PyResult<Vec<_>>>().map(Value::Array);
    }
    if let Ok(f) = o.getattr("tolist") {
        return to_value(&f.call0()?, depth + 1);
    }
    Err(PyTypeError::new_err(format!("filter input of type {} is not supported", o.get_type().name()?)))
}

/// One caller's instance of a filter.
#[pyclass(module = "openvital._core")]
struct Session {
    modname: String,
    inner: Mutex<api::Session>,
}

#[pymethods]
impl Session {
    #[new]
    fn new(modname: &str) -> PyResult<Self> {
        match api::new_session(modname) {
            Some(s) => Ok(Session { modname: modname.to_owned(), inner: Mutex::new(s) }),
            None => Err(PyKeyError::new_err(format!("no built-in filter named '{modname}'"))),
        }
    }

    #[getter]
    fn modname(&self) -> &str {
        &self.modname
    }

    /// Run the filter on one window. Returns the result as JSON text
    /// (`null`, or a list of tracks), exactly what the filter server sends.
    #[pyo3(signature = (inp, opt, interval, overlap))]
    fn run(
        &self,
        py: Python<'_>,
        inp: &Bound<'_, PyAny>,
        opt: &Bound<'_, PyAny>,
        interval: &Bound<'_, PyAny>,
        overlap: &Bound<'_, PyAny>,
    ) -> PyResult<String> {
        let mut m = Map::with_capacity(4);
        m.insert("inputs".into(), to_value(inp, 0)?);
        m.insert("options".into(), to_value(opt, 0)?);
        m.insert("interval".into(), to_value(interval, 0)?);
        m.insert("overlap".into(), to_value(overlap, 0)?);
        let posts = Value::Object(m);
        py.detach(|| {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            api::invoke(&self.modname, &mut s, &posts)
        })
        .map_err(PyRuntimeError::new_err)
    }
}

/// The built-in filters as JSON text: what the server returns on `GET /`.
#[pyfunction]
fn filter_list() -> &'static str {
    api::FILTER_LIST
}

/// Whether the filter carries values from one call to the next (needs its own session per caller).
#[pyfunction]
fn is_stateful(modname: &str) -> bool {
    api::is_stateful(modname)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Session>()?;
    m.add_function(wrap_pyfunction!(filter_list, m)?)?;
    m.add_function(wrap_pyfunction!(is_stateful, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
