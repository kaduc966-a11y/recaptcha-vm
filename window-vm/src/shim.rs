//! §13.1 the python subprocess calls — the Rust engine calls solve_service.py's SHIM faces
//! (built stage 2): `transcribe --audio-b64 -` (MP3 base64 on stdin → cleaned transcript on
//! stdout) and `classify --img-b64 <b64> --targets "…"`. All shim logs go to the child's
//! stderr; stdout carries exactly one line. Vision deps missing → the shim prints
//! {"skipped":"deps_missing"} and the engine re-rolls WITHOUT consuming an attempt (§10.4
//! step 4b). The interpreter resolves RC_PYTHON → python3 → python (§6.1 RC_PYTHON).

use anyhow::{Context as _, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

struct TranscriberWorker {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

static WORKERS: OnceLock<Mutex<HashMap<String, TranscriberWorker>>> = OnceLock::new();

fn spawn_worker(exe: &str, model: &str) -> Result<TranscriberWorker> {
    let root = project_root()?;
    let mut child = Command::new(exe)
        .args(["solve_service.py", "worker", "--model", model])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("spawn {exe} solve_service.py worker --model {model}"))?;
    let stdin = child.stdin.take().context("transcriber stdin unavailable")?;
    let stdout = BufReader::new(child.stdout.take().context("transcriber stdout unavailable")?);
    Ok(TranscriberWorker { _child: child, stdin, stdout })
}

pub fn resolve_python() -> String {
    if let Ok(p) = std::env::var("RC_PYTHON") {
        if !p.trim().is_empty() {
            return p;
        }
    }
    for c in ["python3", "python"] {
        if Command::new(c)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            return c.to_string();
        }
    }
    "python".to_string()
}

/// The persistent whisper shim: MP3 bytes in → the CLEANED transcript out. One Python
/// worker per model stays alive for the process lifetime (model loaded once, reused across
/// rounds and server requests) instead of paying import + model load on every solve.
pub fn transcribe(mp3_bytes: &[u8], model: &str, dump_dir: Option<&Path>) -> Result<String> {
    use base64::Engine as _;
    let b64 = base64::engine::general_purpose::STANDARD.encode(mp3_bytes);
    if let Some(dir) = dump_dir {
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join("challenge.mp3"), mp3_bytes);
    }
    let exe = resolve_python();
    let key = model.to_string();
    let mut workers = WORKERS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| anyhow::anyhow!("transcriber worker table poisoned"))?;
    let mut last_error = None;
    for attempt in 0..2 {
        if !workers.contains_key(&key) {
            workers.insert(key.clone(), spawn_worker(&exe, &key)?);
        }
        let worker = workers.get_mut(&key).expect("worker inserted");
        let exchange = (|| -> Result<String> {
            worker.stdin.write_all(b64.as_bytes())?;
            worker.stdin.write_all(b"\n")?;
            worker.stdin.flush()?;
            let mut line = String::new();
            let read = worker.stdout.read_line(&mut line)?;
            if read == 0 {
                anyhow::bail!("transcriber worker closed stdout");
            }
            let reply: serde_json::Value = serde_json::from_str(line.trim())
                .with_context(|| format!("worker reply is not JSON: {:?}", line.trim()))?;
            if reply.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                anyhow::bail!(
                    "worker error: {}",
                    reply.get("error").and_then(|v| v.as_str()).unwrap_or("unknown")
                );
            }
            Ok(reply
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string())
        })();
        match exchange {
            Ok(text) => {
                eprintln!(
                    "[transcribe] worker model={model} cleaned={:?}",
                    &text[..text.len().min(60)]
                );
                return Ok(text);
            }
            Err(error) => {
                // Drop the dead worker; retry once on a fresh process.
                workers.remove(&key);
                eprintln!("[transcribe] worker failed (attempt {}): {error}", attempt + 1);
                last_error = Some(error);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("transcriber unavailable")))
}

/// The YOLO/CLIP classify shim: base64 JPEG + target labels → {"indices":[…]} on success,
/// {"skipped":"deps_missing"} when the optional vision deps are absent (exit 0 — the engine
/// re-rolls without consuming an attempt), crash → Err.
pub fn classify(img_bytes: &[u8], targets: &[String], _grid: usize) -> Result<ClassifyOut> {
    use base64::Engine as _;
    let b64 = base64::engine::general_purpose::STANDARD.encode(img_bytes);
    let exe = resolve_python();
    let out = Command::new(&exe)
        .args([
            "solve_service.py",
            "classify",
            "--img-b64",
            &b64,
            "--targets",
            &targets.join(","),
        ])
        .current_dir(project_root()?)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .output()
        .with_context(|| format!("spawn {exe} solve_service.py classify"))?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let j: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("classify shim stdout is not JSON: {text:?}"))?;
    if j.get("skipped").and_then(|v| v.as_str()) == Some("deps_missing") {
        return Ok(ClassifyOut::Skipped);
    }
    let indices = j
        .get("indices")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect::<Vec<_>>())
        .unwrap_or_default();
    Ok(ClassifyOut::Indices(indices))
}

#[derive(Debug)]
pub enum ClassifyOut {
    Indices(Vec<i64>),
    Skipped,
}

impl ClassifyOut {
    pub fn is_deps_missing(&self) -> bool {
        matches!(self, ClassifyOut::Skipped)
    }
}

/// The rc_jsdom/ project root — the shim MUST run there (its argparse expects its own file
/// and the whisper models cache beside it). Resolution: cwd that holds solve_service.py
/// first, then ANY ancestor of the exe holding solve_service.py — a standalone exe shipped
/// at a repo root resolves to that root, no fixed depth assumed.
fn project_root() -> Result<&'static Path> {
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("solve_service.py").exists() {
            return Ok(Box::leak(cwd.into_boxed_path()));
        }
    }
    let exe = std::env::current_exe().context("locate the binary")?;
    for anc in exe.ancestors() {
        if anc.join("solve_service.py").exists() {
            return Ok(Box::leak(anc.to_path_buf().into_boxed_path()));
        }
    }
    Err(anyhow::anyhow!(
        "cannot resolve the root holding solve_service.py from {exe:?}"
    ))
}
