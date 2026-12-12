//! What a filter returns, written the way Python's `json.dumps` writes it.

/// A JSON number: float, integer, or a token echoed from the request (the interval).
#[derive(Debug, Clone)]
pub enum N {
    F(f64),
    I(i64),
    Raw(String),
    /// A text value (label tracks).
    S(String),
}

/// One output track: (dt, val) samples.
pub type Trk = Vec<(N, N)>;

#[derive(Debug, Clone)]
pub enum Out {
    /// The Python filter returned None.
    Null,
    Tracks(Vec<Trk>),
    /// Tracks of which some are waves.
    Mixed(Vec<Track>),
}

#[derive(Debug, Clone)]
pub enum Track {
    Recs(Trk),
    /// `{"srate": ..., "vals": [...]}`; NaN samples are written as null.
    Wave { srate: N, vals: Vec<f64> },
}

fn num(v: &N) -> String {
    match v {
        N::I(i) => i.to_string(),
        N::Raw(s) => s.clone(),
        N::S(s) => serde_json::Value::String(s.clone()).to_string(),
        N::F(f) if f.is_nan() => "NaN".into(),
        N::F(f) if f.is_infinite() => if *f > 0.0 { "Infinity".into() } else { "-Infinity".into() },
        N::F(f) => {
            let mut b = ryu::Buffer::new();
            b.format_finite(*f).to_string()
        }
    }
}

/// One record track; a record whose time or value is NaN / infinite is not sent
/// (openvital.clean_result: "no value" is the absence of a record).
fn recs(t: &Trk) -> String {
    let finite = |v: &N| !matches!(v, N::F(f) if !f.is_finite());
    let parts: Vec<String> = t
        .iter()
        .filter(|(dt, val)| finite(dt) && finite(val))
        .map(|(dt, val)| format!("{{\"dt\": {}, \"val\": {}}}", num(dt), num(val)))
        .collect();
    format!("[{}]", parts.join(", "))
}

impl Out {
    pub fn one(dt: &N, val: f64) -> Trk {
        vec![(dt.clone(), N::F(val))]
    }

    pub fn dumps(&self) -> String {
        match self {
            Out::Null => "null".into(),
            Out::Tracks(trks) => {
                let parts: Vec<String> = trks.iter().map(|t| recs(t)).collect();
                format!("[{}]", parts.join(", "))
            }
            Out::Mixed(trks) => {
                let parts: Vec<String> = trks
                    .iter()
                    .map(|t| match t {
                        Track::Recs(t) => recs(t),
                        Track::Wave { srate, vals } => {
                            let mut s = format!("{{\"srate\": {}, \"vals\": [", num(srate));
                            for (i, v) in vals.iter().enumerate() {
                                if i > 0 {
                                    s.push_str(", ");
                                }
                                if v.is_finite() {
                                    s.push_str(&num(&N::F(*v)));
                                } else {
                                    s.push_str("null");
                                }
                            }
                            s.push_str("]}");
                            s
                        }
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
        }
    }
}
