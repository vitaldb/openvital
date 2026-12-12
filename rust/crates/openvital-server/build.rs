//! Versions for the worker's HELLO: openvital (the Python package's version and the git
//! commit) and openecg-core (from Cargo.lock). Where the source has no .git (an archive, a
//! release build), OPENVITAL_GIT_REV gives the commit.
use std::path::Path;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let lock = root.join("rust/Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock.display());
    let mut openecg = "unknown".to_string();
    if let Ok(s) = std::fs::read_to_string(&lock) {
        // [[package]] name = "openecg-core" version = "..." source = "git+...#<commit>"
        if let Some(i) = s.find("name = \"openecg-core\"") {
            let block = &s[i..s[i..].find("\n\n").map_or(s.len(), |e| i + e)];
            let field = |k: &str| block.lines().find_map(|l| l.strip_prefix(k)).map(|v| v.trim_matches('"').to_string());
            let ver = field("version = ").unwrap_or_default();
            let commit = field("source = ").and_then(|s| s.rsplit('#').next().map(|c| c.chars().take(7).collect::<String>()));
            openecg = match commit {
                Some(c) => format!("{ver}+{c}"),
                None => ver,
            };
        }
    }
    let py = root.join("pyproject.toml");
    println!("cargo:rerun-if-changed={}", py.display());
    let mut openvital = std::fs::read_to_string(&py)
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("version = ").map(|v| v.trim_matches('"').to_string())))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    println!("cargo:rerun-if-env-changed=OPENVITAL_GIT_REV");
    let git = root.join(".git");
    if let Some(rev) = std::env::var("OPENVITAL_GIT_REV").ok().map(|r| r.trim().chars().take(7).collect::<String>()).filter(|r| !r.is_empty()) {
        openvital = format!("{openvital}+{rev}");
    } else if git.join("HEAD").exists() {
        println!("cargo:rerun-if-changed={}", git.join("HEAD").display());
        if let Ok(head) = std::fs::read_to_string(git.join("HEAD")) {
            if let Some(r) = head.trim().strip_prefix("ref: ") {
                let f = git.join(r);
                if f.exists() {
                    println!("cargo:rerun-if-changed={}", f.display());
                }
            }
        }
        if let Ok(o) = std::process::Command::new("git").args(["-C", &root.to_string_lossy(), "rev-parse", "--short=7", "HEAD"]).output() {
            let c = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if o.status.success() && !c.is_empty() {
                openvital = format!("{openvital}+{c}");
            }
        }
    }
    println!("cargo:rustc-env=OPENVITAL_VERSION={openvital}");
    println!("cargo:rustc-env=OPENECG_VERSION={openecg}");
}
