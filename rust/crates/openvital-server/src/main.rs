//! openvital filter server.
//!
//! The openvital filter protocol over HTTP (what Vital Recorder speaks):
//!   GET  /            -> JSON list of filters
//!   POST /<modname>   -> gzip JSON {invokeid, inputs, interval, overlap, options} in, gzip JSON out
//! `<modname>` is the filter's name (`abp_ppv`); the old module path (`filters.abp_ppv`,
//! `filters/abp_ppv`) means the same. Values a filter carries from one call to the next live
//! in a session keyed by (filter, invokeid), so many beds share one process without their
//! states mixing. Idle sessions are dropped after SESSION_TTL.
//!
//!   openvital [PORT] [HOST] [--forward URL]     (defaults 3000, 0.0.0.0)
//!   openvital --worker [--threads N]            (a host's filter process, see worker.rs)
//!
//! `--forward http://127.0.0.1:3001` names another filter server speaking the same protocol,
//! running next to this one (e.g. `python -m openvital` with filters users wrote). A filter
//! that is not built in here is passed on to it unchanged and listed by `GET /`, so clients
//! see one server with every filter. A filter that exists on both sides is computed here.
//! `--python URL` is the old name of `--forward`.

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
const FORWARD_TIMEOUT: Duration = Duration::from_secs(60);

struct Entry {
    session: Arc<Mutex<Session>>,
    used: Instant,
}

#[derive(Clone)]
struct App {
    sessions: Arc<Mutex<HashMap<(String, String), Entry>>>,
    /// The server that computes what is not built in here.
    forward: Option<Arc<Forward>>,
}

struct Forward {
    url: String,
    client: Client<HttpConnector, Full<Bytes>>,
}

impl Forward {
    async fn send(&self, method: Method, path: &str, body: Bytes) -> Result<(StatusCode, Bytes), String> {
        let req = Request::builder()
            .method(method)
            .uri(format!("{}/{}", self.url, path))
            .body(Full::new(body))
            .map_err(|e| e.to_string())?;
        let resp = tokio::time::timeout(FORWARD_TIMEOUT, self.client.request(req))
            .await
            .map_err(|_| "timed out".to_string())?
            .map_err(|e| e.to_string())?;
        let status = resp.status();
        let body = resp.into_body().collect().await.map_err(|e| e.to_string())?.to_bytes();
        Ok((status, body))
    }
}

/// `GET /`: the built-in filters, then those only the forward server has.
async fn list(State(app): State<App>) -> Response {
    let mut all: Vec<Value> = serde_json::from_str(api::FILTER_LIST).unwrap();
    if let Some(fw) = &app.forward {
        match fw.send(Method::GET, "", Bytes::new()).await {
            Ok((s, body)) if s.is_success() => match serde_json::from_slice::<Vec<Value>>(&body) {
                Ok(theirs) => all.extend(theirs.into_iter().filter(|f| {
                    f.get("modname").and_then(Value::as_str).is_some_and(|m| api::builtin(m).is_none())
                })),
                Err(e) => eprintln!("forward server: filter list is not JSON: {e}"),
            },
            Ok((s, _)) => eprintln!("forward server: filter list: HTTP {s}"),
            Err(e) => eprintln!("forward server: filter list: {e}"),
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
    let Some(builtin) = api::builtin(&modname) else {
        if let Some(fw) = &app.forward {
            // not built in: the forward server computes it (request and answer pass through as they are)
            return match fw.send(Method::POST, &modname, body).await {
                Ok((status, out)) => (status, [(header::CONTENT_TYPE, "application/octet-stream")], out).into_response(),
                Err(e) => {
                    eprintln!("filter '{modname}': forward server: {e}");
                    StatusCode::BAD_GATEWAY.into_response()
                }
            };
        }
        let msg = json!({"error": format!("filter '{modname}' is not loaded.")}).to_string();
        return (StatusCode::SERVICE_UNAVAILABLE, [(header::CONTENT_TYPE, "application/json")], msg).into_response();
    };
    let modname = builtin.to_string();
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

mod worker;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--worker") {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or((cores - 1).clamp(1, 16));
        worker::run(threads);
    }
    tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("runtime").block_on(serve());
}

async fn serve() {
    let (mut port, mut host) = (3000u16, "0.0.0.0".to_string());
    let mut forward_url: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--forward" || a == "--python" {
            forward_url = args.next().map(|u| u.trim_end_matches('/').to_string());
        } else if let Ok(p) = a.parse::<u16>() {
            port = p;
        } else if a == "localhost" {
            host = "127.0.0.1".into();
        } else if a.parse::<std::net::Ipv4Addr>().is_ok() {
            host = a;
        }
    }
    let forward = forward_url.map(|url| {
        println!("filters that are not built in go to {url}");
        Arc::new(Forward { url, client: Client::builder(TokioExecutor::new()).build_http() })
    });
    let app = App { sessions: Default::default(), forward };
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
