//! Request -> filter -> response text. One entry point for the HTTP server (and later the
//! Python binding): `invoke(modname, session, posts)` takes the parsed request body and
//! returns the JSON text the Python server would send.

use crate::dsp::Res;
use crate::filters::*;
use crate::out::*;
use serde_json::Value;

/// Filter list for `GET /`, generated from the Python modules' `cfg`
/// (`parity/dump_cfgs.py`), so both servers describe a filter identically.
pub const FILTER_LIST: &str = include_str!("../filters.json");

/// What one bed's filter instance carries from call to call.
pub enum Session {
    Stateless,
    AbpPpv(abp_ppv::State),
    PlethPvi(pleth_pvi::State),
    PlethDpop(pleth_dpop::State),
    PlethSpi(pleth_spi::State),
    Pkpd(pkpd_3comp::State),
    EcgQrs(ecg_qrs_detector::State),
    EcgBeatNoise(ecg_beat_noise_detector::State),
    AbpAuc65(abp_auc65::State),
    Edi(edi::State),
    EcgAfBurden(ecg_af_burden::State),
}

/// A fresh session for the filter, or None when the filter is not ported.
pub fn new_session(modname: &str) -> Option<Session> {
    Some(match modname {
        "abp_ppv" => Session::AbpPpv(Default::default()),
        "pleth_pvi" => Session::PlethPvi(Default::default()),
        "pleth_dpop" => Session::PlethDpop(Default::default()),
        "pleth_spi" => Session::PlethSpi(Default::default()),
        "pkpd_3comp" => Session::Pkpd(Default::default()),
        "ecg_qrs_detector" => Session::EcgQrs(Default::default()),
        "ecg_beat_noise_detector" => Session::EcgBeatNoise(Default::default()),
        "abp_auc65" => Session::AbpAuc65(Default::default()),
        "edi" => Session::Edi(Default::default()),
        "ecg_af_burden" => Session::EcgAfBurden(Default::default()),
        "pleth_ptt" | "ecg_hrv" | "eeg_fft" | "resp_compliance" | "nirs_cox" | "abp_hpi"
        | "sv_dlapco" | "ecg_classifier" | "ecg_annotator" | "ecg_mtwa" | "ecg_qtc" => Session::Stateless,
        _ => return None,
    })
}

/// The built-in filter a name means: the name itself, or the name without the `filters.` /
/// `filters/` prefix of the module path that older configs carry (`filters.abp_ppv`).
/// None when it is not built in.
pub fn builtin(modname: &str) -> Option<&str> {
    if new_session(modname).is_some() {
        return Some(modname);
    }
    let bare = modname.strip_prefix("filters.").or_else(|| modname.strip_prefix("filters/"))?;
    new_session(bare).is_some().then_some(bare)
}

pub fn is_stateful(modname: &str) -> bool {
    !matches!(new_session(modname), Some(Session::Stateless) | None)
}

/// A wave track `{srate, vals}` -> (samples with NaN for null, srate); None without srate.
fn wave(trk: &Value) -> Res<Option<(Vec<f64>, f64)>> {
    let Some(srate) = trk.get("srate") else { return Ok(None) };
    let srate = srate.as_f64().ok_or("srate is not a number")?;
    let vals = trk.get("vals").and_then(Value::as_array).ok_or("'vals'")?;
    Ok(Some((vals.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect(), srate)))
}

/// The k-th input track in request order.
fn nth(inputs: &Value, k: usize) -> Res<&Value> {
    inputs.as_object().and_then(|m| m.values().nth(k)).ok_or_else(|| "list index out of range".to_string())
}

fn named<'a>(inputs: &'a Value, name: &str) -> Res<&'a Value> {
    inputs.get(name).ok_or_else(|| format!("'{name}'"))
}

/// A numeric track `[{dt, val}, ...]`.
fn nums(trk: &Value) -> Res<Vec<(f64, f64)>> {
    trk.as_array()
        .ok_or("numeric track is not a list")?
        .iter()
        .map(|e| match (e.get("dt").and_then(Value::as_f64), e.get("val").and_then(Value::as_f64)) {
            (Some(dt), Some(val)) => Ok((dt, val)),
            _ => Err("numeric sample without a number in dt / val".to_string()),
        })
        .collect()
}

/// An optional track by name: its samples, or none when it is missing or empty.
fn opt_nums(inputs: &Value, name: &str) -> Res<Vec<(f64, f64)>> {
    match inputs.get(name) {
        Some(t) if t.is_array() => nums(t),
        _ => Ok(vec![]),
    }
}

/// An optional wave by name: None when it is missing or has no samples.
fn opt_wave(inputs: &Value, name: &str) -> Res<Option<(Vec<f64>, f64)>> {
    match inputs.get(name) {
        Some(t) => Ok(wave(t)?.filter(|(v, sr)| *sr > 0.0 && v.iter().any(|x| x.is_finite()))),
        None => Ok(None),
    }
}

/// An option given as a number or as text; None when it is missing, empty or not a number.
fn opt_f64(posts: &Value, name: &str) -> Option<f64> {
    match posts.get("options")?.get(name)? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Python's int() of an option value.
fn py_int(v: &Value, what: &str) -> Res<f64> {
    match v {
        Value::Number(n) => n.as_f64().map(f64::trunc).ok_or_else(|| format!("{what} is not a number")),
        Value::String(s) => s.trim().parse::<i64>().map(|i| i as f64).map_err(|_| format!("invalid literal for int(): '{s}'")),
        Value::Bool(b) => Ok(*b as i64 as f64),
        _ => Err(format!("{what} is not a number")),
    }
}

/// Age, sex, weight and height of `sv_dlapco`: the defaults unless all four are given.
fn demog(opt: Option<&Value>) -> Res<sv_dlapco::Demog> {
    let Some(o) = opt.and_then(Value::as_object) else { return Ok(Default::default()) };
    let (Some(age), Some(sex), Some(wt), Some(ht)) = (o.get("age"), o.get("sex"), o.get("weight"), o.get("height")) else {
        return Ok(Default::default());
    };
    let sex = match sex {
        Value::String(s) if s == "M" => 1.0,
        Value::String(s) if s == "F" => 0.0,
        Value::String(s) => return Err(format!("opt_sex must be \"M\" or \"F\". current value: {s}")),
        v => {
            let x = py_int(v, "sex")?;
            if x != 0.0 && x != 1.0 {
                return Err(format!("opt_sex must be 1 or 0 current value: {x}"));
            }
            x
        }
    };
    Ok(sv_dlapco::Demog { age: py_int(age, "age")?, sex, wt: py_int(wt, "weight")?, ht: py_int(ht, "height")? })
}

pub fn invoke(modname: &str, session: &mut Session, posts: &Value) -> Res<String> {
    let inputs = posts.get("inputs").ok_or("'inputs'")?;
    let interval_v = posts.get("interval").ok_or("'interval'")?;
    let overlap_v = posts.get("overlap").ok_or("'overlap'")?;
    let interval = N::Raw(interval_v.to_string());
    let num = |v: &Value, what: &str| v.as_f64().ok_or_else(|| format!("{what} is not a number"));
    let int = |v: &Value, what: &str| v.as_i64().ok_or_else(|| format!("{what} is not an integer"));

    macro_rules! first_wave {
        () => {
            match wave(nth(inputs, 0)?)? {
                Some(w) => w,
                None => return Ok(Out::Null.dumps()),
            }
        };
    }

    let out = match (modname, session) {
        ("abp_ppv", Session::AbpPpv(st)) => {
            let (vals, srate) = first_wave!();
            // option "method": "Aboy" (or anything starting with a); otherwise, or with no
            // method, "Philips type" (the default since 2026-12-13)
            let aboy = posts.get("options").and_then(|o| o.get("method")).and_then(Value::as_str).is_some_and(|m| m.trim().to_lowercase().starts_with('a'));
            if !aboy {
                match abp_ppv::run_philips(&vals, srate)? {
                    None => Out::Null,
                    Some(v) => Out::Tracks(vec![Out::one(&interval, v), vec![], vec![]]),
                }
            } else {
                // Aboy reads the last 30 s of the window
                let keep = ((abp_ppv::DEFAULT_SECONDS * srate).round() as usize).min(vals.len());
                match abp_ppv::run(&vals[vals.len() - keep..], srate, st)? {
                    None => Out::Null,
                    Some(o) => Out::Tracks(vec![Out::one(&interval, o.ppv), Out::one(&interval, o.spv), Out::one(&interval, o.rr)]),
                }
            }
        }
        ("pleth_pvi", Session::PlethPvi(st)) => {
            let (vals, srate) = first_wave!();
            pleth_pvi::run(&vals, srate, &interval, st)?
        }
        ("pleth_dpop", Session::PlethDpop(st)) => {
            let (vals, srate) = first_wave!();
            pleth_dpop::run(&vals, srate, &interval, st)?
        }
        ("pleth_spi", Session::PlethSpi(st)) => {
            let (vals, srate) = first_wave!();
            pleth_spi::run(&vals, srate, st)?
        }
        ("pleth_ptt", _) => {
            let (Some((ecg, es)), Some((pleth, ps))) = (wave(nth(inputs, 0)?)?, wave(nth(inputs, 1)?)?) else {
                return Ok(Out::Null.dumps());
            };
            pleth_ptt::run(&ecg, es, &pleth, ps, num(interval_v, "interval")?, num(overlap_v, "overlap")?)?
        }
        ("ecg_hrv", _) => {
            let (vals, srate) = first_wave!();
            ecg_hrv::run(&vals, srate, &interval, num(overlap_v, "overlap")?)?
        }
        ("ecg_qrs_detector", Session::EcgQrs(st)) => {
            let (vals, srate) = first_wave!();
            ecg_qrs_detector::run(&vals, srate, num(overlap_v, "overlap")?, st)?
        }
        ("eeg_fft", _) => {
            let (vals, srate) = first_wave!();
            eeg_fft::run(&vals, srate, &interval)?
        }
        ("pkpd_3comp", Session::Pkpd(st)) => {
            let conc = nums(named(inputs, "PUMP1_CONC")?)?;
            if !conc.iter().any(|c| c.1 > 0.0) {
                return Ok(Out::Null.dumps());
            }
            let opt = posts.get("options").ok_or("'options'")?;
            let field = |k: &str| opt.get(k).ok_or_else(|| format!("'{k}'"));
            let text = |k: &str| field(k).map(|v| v.as_str().unwrap_or("").to_string());
            // a number, or a number written as text (a host's config gives options as text)
            let num = |v: &Value, what: &str| match v {
                Value::String(t) => t.trim().parse::<f64>().map_err(|_| format!("{what} is not a number")),
                v => num(v, what),
            };
            let options = pkpd_3comp::Options {
                model: text("model")?,
                age: num(field("age")?, "age")?,
                sex: text("sex")?,
                wt: num(field("wt")?, "wt")?,
                ht: num(field("ht")?, "ht")?,
            };
            let n = usize::try_from(int(interval_v, "interval")?).unwrap_or(0);
            pkpd_3comp::run(&nums(named(inputs, "PUMP1_VOL")?)?, &conc, n, &options, st)?
        }
        ("resp_compliance", _) => {
            // volume, flow, pressure: by the names VOL / AWF / AWP, else in request order
            let obj = inputs.as_object().ok_or("inputs is not an object")?;
            let trks: Vec<&Value> = if ["VOL", "AWF", "AWP"].iter().all(|k| obj.contains_key(*k)) {
                vec![&obj["VOL"], &obj["AWF"], &obj["AWP"]]
            } else if obj.len() >= 3 {
                obj.values().take(3).collect()
            } else {
                return Ok(Out::Null.dumps());
            };
            let (Some((v, vs)), Some((f, fs)), Some((p, ps))) = (wave(trks[0])?, wave(trks[1])?, wave(trks[2])?) else {
                return Ok(Out::Null.dumps());
            };
            if vs != ps || vs != fs {
                return Ok(Out::Null.dumps());
            }
            resp_compliance::run(&v, &f, &p)?
        }
        ("nirs_cox", _) => {
            let dt_last = int(interval_v, "interval")?;
            nirs_cox::run(&nums(named(inputs, "ART1_MBP")?)?, &nums(named(inputs, "SCO2_R")?)?, dt_last, &interval)?
        }
        ("abp_hpi", _) => {
            let (vals, srate) = first_wave!();
            abp_hpi::run(&vals, srate, &interval)?
        }
        ("sv_dlapco", _) => {
            let (vals, srate) = first_wave!();
            sv_dlapco::run(&vals, srate, &interval, &demog(posts.get("options"))?)?
        }
        ("ecg_classifier", _) => {
            let (vals, srate) = first_wave!();
            ecg_classifier::run(&vals, srate, num(overlap_v, "overlap")?)?
        }
        ("ecg_beat_noise_detector", Session::EcgBeatNoise(st)) => match wave(nth(inputs, 0)?)? {
            Some((vals, srate)) => ecg_beat_noise_detector::run(&vals, srate, num(overlap_v, "overlap")?, st)?,
            None => Out::Tracks(vec![vec![]]),
        },
        ("ecg_annotator", _) => {
            let (vals, srate) = first_wave!();
            ecg_annotator::run(&vals, srate, num(overlap_v, "overlap")?)?
        }
        ("ecg_mtwa", _) => {
            let (vals, srate) = first_wave!();
            ecg_mtwa::run(&vals, srate, num(overlap_v, "overlap")?)?
        }
        ("abp_auc65", Session::AbpAuc65(st)) => {
            let art = opt_wave(inputs, "ART")?;
            let threshold = opt_f64(posts, "threshold").unwrap_or(65.0);
            abp_auc65::run(art.as_ref().map(|(v, s)| (v.as_slice(), *s)), &opt_nums(inputs, "NIBP_MBP")?, num(interval_v, "interval")?, num(overlap_v, "overlap")?, threshold, st)?
        }
        ("edi", Session::Edi(st)) => {
            let art = opt_wave(inputs, "ART")?;
            let (sbp, dbp, hr, spo2, hb) = (opt_nums(inputs, "NIBP_SBP")?, opt_nums(inputs, "NIBP_DBP")?, opt_nums(inputs, "HR")?, opt_nums(inputs, "SPO2")?, opt_nums(inputs, "HB")?);
            let inp = edi::Inputs { art: art.as_ref().map(|(v, s)| (v.as_slice(), *s)), nibp_sbp: &sbp, nibp_dbp: &dbp, hr: &hr, spo2: &spo2, hb: &hb };
            let opt = edi::Options { hb: opt_f64(posts, "hb"), height: opt_f64(posts, "height"), weight: opt_f64(posts, "weight"), threshold: opt_f64(posts, "threshold").unwrap_or(edi::THRESHOLD) };
            edi::run(&inp, &opt, num(interval_v, "interval")?, num(overlap_v, "overlap")?, st)?
        }
        ("ecg_af_burden", Session::EcgAfBurden(st)) => match wave(nth(inputs, 0)?)? {
            Some((vals, srate)) => ecg_af_burden::run(&vals, srate, num(interval_v, "interval")?, num(overlap_v, "overlap")?, st)?,
            None => Out::Tracks(vec![vec![], vec![], vec![], vec![]]),
        },
        ("ecg_qtc", _) => {
            let (vals, srate) = first_wave!();
            ecg_qtc::run(&vals, srate, &interval)?
        }
        _ => return Err(format!("filter '{modname}' and its session do not match")),
    };
    Ok(out.dumps())
}
