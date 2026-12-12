//! openvital filter server.
//!
//! Wire protocol of `python -m openvital` (what Vital Recorder speaks):
//!   GET  /            -> JSON list of filters
//!   POST /<modname>   -> gzip JSON {invokeid, inputs, interval, overlap, options} in, gzip JSON out
//! Unlike the Python server, values a filter carries from one call to the next live in a
//! session keyed by (filter, invokeid), so many beds can share one process without their
//! states mixing. Idle sessions are dropped after SESSION_TTL.
//!
//!   openvital [PORT] [HOST] [--python URL]      (defaults 3000, 0.0.0.0)
//!
//! `--python http://127.0.0.1:3001` names a `python -m openvital` server running next to this
//! one. A filter that is not built in here (the model filters, and any filter a user wrote in
//! Python) is passed on to it unchanged and listed by `GET /`, so clients see one server with
//! every filter. A filter that exists on both sides is computed here.

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{header, Method, Request, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router,
};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use http_body_util::{BodyExt, Full};
use hyper_util::{client::legacy::{connect::HttpConnector, Client}, rt::TokioExecutor};
use openvital_core::api::{self, Session};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io::{Read, Write},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const SESSION_TTL: Duration = Duration::from_secs(3600);
const PYTHON_TIMEOUT: Duration = Duration::from_secs(60);

struct Entry {
    session: Arc<Mutex<Session>>,
    used: Instant,
}

#[derive(Clone)]
struct App {
    sessions: Arc<Mutex<HashMap<(String, String), Entry>>>,
    /// The Python filter server that computes what is not built in here.
    python: Option<Arc<Python>>,
}

struct Python {
    url: String,
    client: Client<HttpConnector, Full<Bytes>>,
}

impl Python {
    async fn send(&self, method: Method, path: &str, body: Bytes) -> Result<(StatusCode, Bytes), String> {
        let req = Request::builder()
            .method(method)
            .uri(format!("{}/{}", self.url, path))
            .body(Full::new(body))
            .map_err(|e| e.to_string())?;
        let resp = tokio::time::timeout(PYTHON_TIMEOUT, self.client.request(req))
            .await
            .map_err(|_| "timed out".to_string())?
            .map_err(|e| e.to_string())?;
        let status = resp.status();
        let body = resp.into_body().collect().await.map_err(|e| e.to_string())?.to_bytes();
        Ok((status, body))
    }
}

/// `GET /`: the built-in filters, then those only the Python server has.
async fn list(State(app): State<App>) -> Response {
    let mut all: Vec<Value> = serde_json::from_str(api::FILTER_LIST).unwrap();
    if let Some(py) = &app.python {
        match py.send(Method::GET, "", Bytes::new()).await {
            Ok((s, body)) if s.is_success() => match serde_json::from_slice::<Vec<Value>>(&body) {
                Ok(theirs) => all.extend(theirs.into_iter().filter(|f| {
                    f.get("modname").and_then(Value::as_str).is_some_and(|m| api::new_session(m).is_none())
                })),
                Err(e) => eprintln!("python server: filter list is not JSON: {e}"),
            },
            Ok((s, _)) => eprintln!("python server: filter list: HTTP {s}"),
            Err(e) => eprintln!("python server: filter list: {e}"),
        }
    }
    ([(header::CONTENT_TYPE, "application/json")], Value::Array(all).to_string()).into_response()
}

fn gunzip(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    GzDecoder::new(raw).read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn gzip(raw: &[u8]) -> Vec<u8> {
    let mut e = GzEncoder::new(Vec::new(), Compression::fast());
    e.write_all(raw).unwrap();
    e.finish().unwrap()
}

async fn invoke(State(app): State<App>, Path(modname): Path<String>, body: Bytes) -> Response {
    let modname = modname.rsplit('/').next().unwrap_or("").to_string();
    if api::new_session(&modname).is_none() {
        if let Some(py) = &app.python {
            // not built in: the Python server computes it (request and answer pass through as they are)
            return match py.send(Method::POST, &modname, body).await {
                Ok((status, out)) => (status, [(header::CONTENT_TYPE, "application/octet-stream")], out).into_response(),
                Err(e) => {
                    eprintln!("filter '{modname}': python server: {e}");
                    StatusCode::BAD_GATEWAY.into_response()
                }
            };
        }
        let msg = json!({"error": format!("filter '{modname}' is not loaded.")}).to_string();
        return (StatusCode::SERVICE_UNAVAILABLE, [(header::CONTENT_TYPE, "application/json")], msg).into_response();
    }
    let posts: Value = match gunzip(&body).and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("bad request body: {e}");
            return StatusCode::BAD_REQUEST.into_response();
        }
    };
    let Some(invokeid) = posts.get("invokeid").map(|v| v.to_string()) else {
        eprintln!("filter '{modname}' run error: no invokeid");
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    // only filters that carry values between calls get a session
    let session = if api::is_stateful(&modname) {
        let mut map = app.sessions.lock().unwrap();
        let e = map.entry((modname.clone(), invokeid)).or_insert_with(|| Entry {
            session: Arc::new(Mutex::new(api::new_session(&modname).unwrap())),
            used: Instant::now(),
        });
        e.used = Instant::now();
        e.session.clone()
    } else {
        Arc::new(Mutex::new(Session::Stateless))
    };
    let name = modname.clone();
    let out = tokio::task::spawn_blocking(move || {
        let mut s = session.lock().unwrap_or_else(|p| p.into_inner());
        api::invoke(&name, &mut s, &posts).map(|t| gzip(t.as_bytes()))
    })
    .await;
    match out {
        Ok(Ok(body)) => ([(header::CONTENT_TYPE, "application/octet-stream")], body).into_response(),
        Ok(Err(e)) => {
            eprintln!("filter '{modname}' run error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(e) => {
            eprintln!("filter '{modname}' panicked: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

#[tokio::main]
async fn main() {
    let (mut port, mut host) = (3000u16, "0.0.0.0".to_string());
    let mut python_url: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--python" {
            python_url = args.next().map(|u| u.trim_end_matches('/').to_string());
        } else if let Ok(p) = a.parse::<u16>() {
            port = p;
        } else if a == "localhost" {
            host = "127.0.0.1".into();
        } else if a.parse::<std::net::Ipv4Addr>().is_ok() {
            host = a;
        }
    }
    let python = python_url.map(|url| {
        println!("filters that are not built in go to {url}");
        Arc::new(Python { url, client: Client::builder(TokioExecutor::new()).build_http() })
    });
    let app = App { sessions: Default::default(), python };
    let sweep = app.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            sweep.sessions.lock().unwrap().retain(|_, e| e.used.elapsed() < SESSION_TTL);
        }
    });
    let router = Router::new()
        .route("/", get(list))
        .route("/*modname", post(invoke))
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await.expect("bind");
    println!("serving on http://{host}:{port}");
    axum::serve(listener, router).await.unwrap();
}
