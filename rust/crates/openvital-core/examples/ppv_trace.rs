//! Debug aid: one window per line (comma-separated samples); prints state and raw candidates.
use openvital_core::filters::abp_ppv::*;
use std::io::BufRead;
fn main() {
    let mut st = State::default();
    for line in std::io::stdin().lock().lines() {
        let x: Vec<f64> = line.unwrap().split(',').map(|v| v.trim().parse().unwrap_or(f64::NAN)).collect();
        let mut tr = vec![];
        let before = st.clone();
        let o = run_traced(&x, 100.0, &mut st, Some(&mut tr));
        println!("{:?} | {:?} | {:?} | {:?}", before, tr, o, st);
    }
}
