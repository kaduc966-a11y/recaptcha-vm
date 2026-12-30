//! HTTP solve server (`window-vm --server`) modelled on cfsolve's `cf-server`.
//!
//! Each POST /solve runs an independent v2 solve (own V8 isolate, cookie jar, HTTP client,
//! identity/profile) and returns the minted `g-recaptcha-response` token in JSON.
//! POST /solve-v3 (or POST /solve with `"version":"v3"`) runs the pure-HTTP anchor ->
//! reload flow and returns a v3 token. No dumps are written to disk. `GET /health` is the
//! liveness probe.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::collections::{HashMap, VecDeque};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::chain::{self, ChainOpts};
use crate::emit::SolveReport;

const MAX_BODY: usize = 1 << 20;
const MAX_HEADER: usize = 64 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const PROFILES: &[&str] = &["mac", "win", "linux"];
const DEFAULT_QUEUE_LIMIT: usize = 100;

#[derive(Clone)]
pub struct ServerConfig {
    pub listen: String,
    pub concurrency: usize,
    pub queue_limit: usize,
    pub default_profile: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SolveRequest {
    url: String,
    sitekey: String,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    rounds: Option<u32>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    alias: Option<String>,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    proxy: Option<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
    #[serde(default)]
    solve_image: Option<bool>,
    #[serde(default)]
    window: Option<String>,
    /// `POST /solve` with `"async": true` returns 202 + task id immediately (same as POST /solve/tasks).
    #[serde(default, rename = "async")]
    is_async: bool,
}

// Mirrors cfsolve-v8's latest `CF_QUEUE` server semantics:
// - a request that cannot get a concurrency permit waits in the bounded queue;
// - when the queue is full the server replies 429 "solve queue limit reached";
// - queue slots count waiting requests only, not active solves.
#[derive(Default)]
struct GateState {
    active: usize,
    waiters: VecDeque<mpsc::Sender<()>>,
}

struct SolveGate {
    state: Mutex<GateState>,
    limit: usize,
    queue_limit: usize,
}

struct Permit {
    gate: Arc<SolveGate>,
}

enum Reservation {
    Active(Permit),
    Queued { gate: Arc<SolveGate>, rx: mpsc::Receiver<()> },
}

impl Reservation {
    fn wait(self) -> Result<Permit, &'static str> {
        match self {
            Reservation::Active(permit) => Ok(permit),
            Reservation::Queued { gate, rx } => {
                // The releasing permit increments `active` and hands the slot to this waiter.
                rx.recv().map_err(|_| "solve semaphore closed")?;
                Ok(Permit { gate })
            }
        }
    }
}

impl SolveGate {
    fn new(limit: usize, queue_limit: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState::default()),
            limit: limit.max(1),
            queue_limit,
        })
    }

    /// Non-blocking reservation: takes a permit now, takes a FIFO queue slot now, or
    /// returns "solve queue limit reached" immediately (used for async task submission).
    fn reserve(self: &Arc<Self>) -> Result<Reservation, &'static str> {
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // Fast path: a free permit and nobody waiting ahead of us.
        if state.active < self.limit && state.waiters.is_empty() {
            state.active += 1;
            drop(state);
            return Ok(Reservation::Active(Permit { gate: self.clone() }));
        }
        if state.waiters.len() >= self.queue_limit {
            return Err("solve queue limit reached");
        }
        let (tx, rx) = mpsc::channel::<()>();
        state.waiters.push_back(tx);
        drop(state);
        Ok(Reservation::Queued { gate: self.clone(), rx })
    }

    fn acquire(self: &Arc<Self>) -> Result<Permit, &'static str> {
        self.reserve()?.wait()
    }

    fn stats(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        (state.active, state.waiters.len())
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active = state.active.saturating_sub(1);
        // Strict FIFO handoff: wake the oldest waiter and transfer this permit to it.
        while let Some(waiter) = state.waiters.pop_front() {
            if waiter.send(()).is_ok() {
                state.active += 1;
                break;
            }
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn new_task_id() -> String {
    use rand::RngCore as _;
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct TaskRecord {
    id: String,
    version: String,
    status: &'static str,
    created_at_ms: u64,
    started_at_ms: Option<u64>,
    finished_at_ms: Option<u64>,
    result: Option<Value>,
}

struct TaskStore {
    tasks: Mutex<HashMap<String, TaskRecord>>,
}

impl TaskStore {
    fn new() -> Arc<Self> {
        Arc::new(Self { tasks: Mutex::new(HashMap::new()) })
    }

    fn prune(map: &mut HashMap<String, TaskRecord>) {
        if map.len() < 1024 {
            return;
        }
        let cutoff = now_ms().saturating_sub(30 * 60 * 1000);
        map.retain(|_, task| task.finished_at_ms.map_or(true, |t| t >= cutoff));
        if map.len() >= 1024 {
            let mut completed: Vec<(u64, String)> = map
                .iter()
                .filter_map(|(id, task)| task.finished_at_ms.map(|t| (t, id.clone())))
                .collect();
            completed.sort_unstable();
            for (_, id) in completed.into_iter().take(map.len().saturating_sub(512)) {
                map.remove(&id);
            }
        }
    }

    fn create(&self, version: &str) -> TaskRecord {
        let mut tasks = self.tasks.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::prune(&mut tasks);
        let id = loop {
            let candidate = new_task_id();
            if !tasks.contains_key(&candidate) {
                break candidate;
            }
        };
        let record = TaskRecord {
            id: id.clone(),
            version: version.to_string(),
            status: "queued",
            created_at_ms: now_ms(),
            started_at_ms: None,
            finished_at_ms: None,
            result: None,
        };
        tasks.insert(id, record.clone());
        record
    }

    fn set_running(&self, id: &str) {
        let mut tasks = self.tasks.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(task) = tasks.get_mut(id) {
            task.status = "running";
            task.started_at_ms = Some(now_ms());
        }
    }

    fn finish(&self, id: &str, status: &'static str, result: Value) {
        let mut tasks = self.tasks.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(task) = tasks.get_mut(id) {
            task.status = status;
            task.finished_at_ms = Some(now_ms());
            task.result = Some(result);
        }
    }

    fn get(&self, id: &str) -> Option<Value> {
        let tasks = self.tasks.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        tasks.get(id).map(task_json)
    }
}

impl Clone for TaskRecord {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            version: self.version.clone(),
            status: self.status,
            created_at_ms: self.created_at_ms,
            started_at_ms: self.started_at_ms,
            finished_at_ms: self.finished_at_ms,
            result: self.result.clone(),
        }
    }
}

fn task_json(task: &TaskRecord) -> Value {
    let done = matches!(task.status, "done" | "failed");
    let mut value = json!({
        "ok": task.status != "failed",
        "id": task.id,
        "task_id": task.id,
        "version": task.version,
        "status": task.status,
        "done": done,
        "created_at_ms": task.created_at_ms,
        "started_at_ms": task.started_at_ms,
        "finished_at_ms": task.finished_at_ms,
        "poll": format!("/tasks/{}", task.id),
    });
    if let Some(result) = &task.result {
        if let Some(token) = result.get("token").and_then(Value::as_str) {
            value["token"] = json!(token);
        }
        if task.status == "failed" {
            value["error"] = result.get("error").cloned().unwrap_or_else(|| json!("solve_failed"));
        }
        value["result"] = result.clone();
    }
    value
}

fn submit_task(
    config: ServerConfig,
    gate: Arc<SolveGate>,
    tasks: Arc<TaskStore>,
    request: SolveRequest,
    version_hint: Option<&str>,
) -> Result<Value, (u16, &'static str)> {
    let reservation = gate.reserve().map_err(|error| (429u16, error))?;
    let version = if version_hint == Some("v3") || wants_v3(&request) { "v3" } else { "v2" };
    let record = tasks.create(version);
    let id = record.id.clone();
    let task_id = id.clone();
    let task_store = tasks.clone();
    let worker_store = tasks.clone();
    let name = format!("rc-task-{}", &id[..8]);
    let spawn = std::thread::Builder::new()
        .name(name)
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let _permit = match reservation.wait() {
                Ok(permit) => permit,
                Err(error) => {
                    worker_store.finish(&task_id, "failed", json!({"ok": false, "error": error}));
                    return;
                }
            };
            worker_store.set_running(&task_id);
            let started = Instant::now();
            let result = match handle_solve(&config, request) {
                Ok(value) => {
                    let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    let status = if ok { "done" } else { "failed" };
                    (status, value)
                }
                Err(error) => ("failed", error_json(error)),
            };
            eprintln!(
                "[server] task done id={} version={} status={} ok={} elapsed_ms={}",
                task_id,
                version,
                result.0,
                result.1.get("ok").and_then(Value::as_bool).unwrap_or(false),
                started.elapsed().as_millis()
            );
            worker_store.finish(&task_id, result.0, result.1);
        });
    if let Err(error) = spawn {
        task_store.finish(&id, "failed", error_json(format!("spawn task: {error}")));
        return Err((500u16, "failed to spawn solve task"));
    }
    let mut value = task_json(&record);
    value["poll"] = json!(format!("/tasks/{id}"));
    Ok(value)
}

fn env_nonempty(names: &[&str]) -> Option<String> {
    names
        .iter()
        .find_map(|name| std::env::var(name).ok())
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub fn run(config: ServerConfig) -> i32 {
    let listener = match TcpListener::bind(&config.listen) {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("[server] bind {} failed: {error}", config.listen);
            return 2;
        }
    };
    let gate = SolveGate::new(config.concurrency, config.queue_limit);
    let tasks = TaskStore::new();
    eprintln!(
        "[server] recaptcha-v8 listening on {} concurrency={} queue={} profiles={}",
        config.listen,
        config.concurrency.max(1),
        config.queue_limit,
        PROFILES.join(",")
    );
    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(stream) => stream,
            Err(error) => {
                eprintln!("[server] accept error: {error}");
                continue;
            }
        };
        let config = config.clone();
        let gate = gate.clone();
        let tasks = tasks.clone();
        std::thread::spawn(move || handle_connection(stream, config, gate, tasks));
    }
    0
}

fn random_profile() -> String {
    use rand::Rng as _;
    let index = rand::thread_rng().gen_range(0..PROFILES.len());
    PROFILES[index].to_string()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn respond(stream: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{\"ok\":false}".to_vec());
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
        reason(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}

fn error_json(error: impl std::fmt::Display) -> Value {
    json!({"ok": false, "error": error.to_string()})
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let mut buffer = Vec::with_capacity(8192);
    let header_end;
    loop {
        let mut chunk = [0u8; 4096];
        let read = stream.read(&mut chunk).map_err(|e| format!("read failed: {e}"))?;
        if read == 0 {
            return Err("empty request".into());
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(index) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = index;
            break;
        }
        if buffer.len() > MAX_HEADER {
            return Err("request headers too large".into());
        }
    }
    let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let content_length = lines
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if content_length > MAX_BODY {
        return Err("request body too large".into());
    }
    let mut body = buffer[header_end + 4..].to_vec();
    while body.len() < content_length {
        let mut chunk = vec![0u8; (content_length - body.len()).min(8192)];
        let read = stream.read(&mut chunk).map_err(|e| format!("read body failed: {e}"))?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    Ok(HttpRequest { method, path, body })
}

fn solve_response(report: SolveReport, elapsed_ms: u64) -> Value {
    let ok = report.token && report.token_value.is_some();
    let mut value = json!({
        "ok": ok,
        "token": if ok { json!(report.token_value) } else { Value::Null },
        "profile": report.profile,
        "elapsed_ms": elapsed_ms,
        "anchor": report.anchor,
        "reload": report.reload,
        "challenge": report.challenge,
        "solved": report.solved,
        "error": if ok { Value::Null } else { json!(report.error.unwrap_or_else(|| "solve_failed".into())) },
    });
    if !ok {
        value["token"] = Value::Null;
    }
    value
}

fn wants_v3(request: &SolveRequest) -> bool {
    matches!(
        request.version.as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("v3" | "recaptcha-v3" | "recaptcha_v3" | "3")
    )
}

fn handle_solve_v3(request: &SolveRequest, profile: String) -> Result<Value, String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime: {e}"))?;
    let report = runtime.block_on(crate::v3::solve(crate::v3::V3Opts {
        url: request.url.clone(),
        sitekey: request.sitekey.clone(),
        action: request.action.clone().unwrap_or_default(),
        endpoint: request.endpoint.clone().unwrap_or_else(|| "api2".into()),
        profile_id: profile,
        proxy: request.proxy.clone(),
    }));
    let mut value = report.to_json();
    if !report.ok && value.get("error").map(Value::is_null).unwrap_or(true) {
        value["error"] = json!("v3_solve_failed");
    }
    Ok(value)
}

fn handle_solve(config: &ServerConfig, request: SolveRequest) -> Result<Value, String> {
    if request.url.trim().is_empty() {
        return Err("url is required".into());
    }
    if request.sitekey.trim().is_empty() {
        return Err("sitekey is required".into());
    }
    let profile = request
        .profile
        .clone()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| config.default_profile.clone())
        .unwrap_or_else(random_profile);
    if wants_v3(&request) {
        return handle_solve_v3(&request, profile);
    }
    let opts = ChainOpts {
        url: request.url,
        sitekey: request.sitekey,
        profile_id: profile,
        vm_name: "script_7".into(),
        rounds: request.rounds.unwrap_or(8).clamp(1, 16),
        model: request.model.unwrap_or_else(|| "parakeet-v2".into()),
        solve_image: request.solve_image.unwrap_or(false),
        mode: request.mode.unwrap_or_else(|| "demo".into()),
        alias: request.alias.unwrap_or_default(),
        code: request.code.unwrap_or_default(),
        window_off: request.window.as_deref() == Some("off"),
        timeout_ms: request.timeout_ms.unwrap_or(600_000).clamp(5_000, 600_000),
        dump_dir: None,
        proxy: request.proxy,
        page_context: None,
        fresh_session: None,
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime: {e}"))?;
    let started = Instant::now();
    let report = runtime.block_on(chain::solve(opts));
    Ok(solve_response(report, started.elapsed().as_millis() as u64))
}

fn task_id_from_path(path: &str) -> Option<&str> {
    for prefix in ["/tasks/", "/solve/tasks/", "/solve-v3/tasks/"] {
        if let Some(id) = path.strip_prefix(prefix) {
            if !id.is_empty() && !id.contains('/') {
                return Some(id);
            }
        }
    }
    None
}

fn handle_connection(
    mut stream: TcpStream,
    config: ServerConfig,
    gate: Arc<SolveGate>,
    tasks: Arc<TaskStore>,
) {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let request = match read_request(&mut stream) {
        Ok(request) => request,
        Err(error) => {
            let _ = respond(&mut stream, 400, &error_json(error));
            return;
        }
    };
    if request.method == "GET" && request.path == "/health" {
        let (active, queued) = gate.stats();
        let _ = respond(
            &mut stream,
            200,
            &json!({
                "ok": true,
                "solver": "recaptcha-v8",
                "versions": ["v2", "v3"],
                "profiles": PROFILES,
                "concurrency": config.concurrency,
                "queue_limit": config.queue_limit,
                "active": active,
                "queued": queued,
                "task_api": true,
            }),
        );
        return;
    }
    if request.method == "GET" && request.path == "/profiles" {
        let _ = respond(&mut stream, 200, &json!({"ok": true, "profiles": PROFILES}));
        return;
    }
    if request.method == "GET" {
        if let Some(id) = task_id_from_path(&request.path) {
            match tasks.get(id) {
                Some(task) => {
                    let _ = respond(&mut stream, 200, &task);
                }
                None => {
                    let _ = respond(&mut stream, 404, &error_json("task not found"));
                }
            }
            return;
        }
        let _ = respond(&mut stream, 404, &error_json("unknown endpoint"));
        return;
    }
    if request.method != "POST" {
        let _ = respond(&mut stream, 405, &error_json("use POST /solve, POST /solve/tasks or GET /health"));
        return;
    }
    let is_task_path = matches!(
        request.path.as_str(),
        "/solve/tasks" | "/solve-v3/tasks" | "/tasks"
    );
    if !matches!(request.path.as_str(), "/solve" | "/solve-v3" | "/solve/tasks" | "/solve-v3/tasks" | "/tasks") {
        let _ = respond(&mut stream, 404, &error_json("unknown endpoint"));
        return;
    }

    let mut parsed: SolveRequest = match serde_json::from_slice(&request.body) {
        Ok(parsed) => parsed,
        Err(error) => {
            let _ = respond(&mut stream, 400, &error_json(format!("invalid JSON: {error}")));
            return;
        }
    };
    let is_v3_path = request.path == "/solve-v3" || request.path == "/solve-v3/tasks";
    if is_v3_path {
        parsed.version = Some("v3".into());
    }
    if parsed.url.trim().is_empty() {
        let _ = respond(&mut stream, 400, &error_json("url is required"));
        return;
    }
    if parsed.sitekey.trim().is_empty() {
        let _ = respond(&mut stream, 400, &error_json("sitekey is required"));
        return;
    }
    let profile = parsed
        .profile
        .clone()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| config.default_profile.clone())
        .unwrap_or_else(random_profile);
    parsed.profile = Some(profile.clone());
    let async_task = is_task_path || parsed.is_async;
    let url_excerpt: String = parsed.url.chars().take(120).collect();

    if async_task {
        let version = if is_v3_path || wants_v3(&parsed) { "v3" } else { "v2" };
        eprintln!(
            "[server] task queued profile={} version={} url={}",
            profile, version, url_excerpt
        );
        match submit_task(config.clone(), gate.clone(), tasks.clone(), parsed, if version == "v3" { Some("v3") } else { None }) {
            Ok(value) => {
                let _ = respond(&mut stream, 202, &value);
            }
            Err((status, error)) => {
                let _ = respond(&mut stream, status, &error_json(error));
            }
        }
        return;
    }

    // Synchronous compatibility path: hold this request open until the solve finishes.
    let _slot = match gate.acquire() {
        Ok(permit) => permit,
        Err(error) => {
            let _ = respond(&mut stream, 429, &error_json(error));
            return;
        }
    };
    eprintln!(
        "[server] solve start profile={} url={}",
        profile, url_excerpt
    );
    let result = handle_solve(&config, parsed);
    let (status, value) = match result {
        Ok(value) => {
            let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
            if ok { (200, value) } else { (500, value) }
        }
        Err(error) => (400, error_json(error)),
    };
    eprintln!(
        "[server] solve done profile={} status={} ok={} elapsed_ms={}",
        profile,
        status,
        value.get("ok").and_then(Value::as_bool).unwrap_or(false),
        value.get("elapsed_ms").and_then(Value::as_u64).unwrap_or(0)
    );
    let _ = respond(&mut stream, status, &value);
}

pub fn config_from_cli(
    listen: Option<String>,
    concurrency: Option<usize>,
    queue_limit: Option<usize>,
    default_profile: Option<String>,
) -> ServerConfig {
    let listen = listen
        .filter(|value| !value.trim().is_empty())
        .or_else(|| env_nonempty(&["RC_LISTEN", "CF_LISTEN"]))
        .unwrap_or_else(|| "127.0.0.1:8080".into());
    let concurrency = concurrency
        .filter(|value| *value > 0)
        .or_else(|| env_nonempty(&["RC_CONCURRENCY", "CF_CONCURRENCY"]).and_then(|v| v.parse::<usize>().ok()))
        .filter(|value| *value > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
    let queue_limit = queue_limit
        .or_else(|| env_nonempty(&["RC_QUEUE", "CF_QUEUE"]).and_then(|v| v.parse::<usize>().ok()))
        .unwrap_or(DEFAULT_QUEUE_LIMIT);
    let default_profile = default_profile
        .filter(|value| !value.trim().is_empty())
        .or_else(|| env_nonempty(&["RC_PROFILE", "CF_MACHINE"]))
        .map(|value| {
            // CF_MACHINE is a directory in cfsolve (`profiles/linux`); keep only its leaf.
            std::path::Path::new(&value)
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
                .unwrap_or(value)
        });
    ServerConfig { listen, concurrency, queue_limit, default_profile }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_for(gate: &Arc<SolveGate>, active: usize, queued: usize) {
        for _ in 0..500 {
            if gate.stats() == (active, queued) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("gate state {:?} never reached ({active}, {queued})", gate.stats());
    }

    #[test]
    fn busy_request_queues_then_queue_limit_returns_429_error() {
        let gate = SolveGate::new(1, 1);
        let first = gate.acquire().unwrap();
        assert_eq!(gate.stats(), (1, 0));

        let waiter_gate = gate.clone();
        let waiter = std::thread::spawn(move || waiter_gate.acquire());
        wait_for(&gate, 1, 1);
        assert_eq!(gate.acquire().err(), Some("solve queue limit reached"));

        drop(first);
        let second = waiter.join().unwrap().unwrap();
        assert_eq!(gate.stats(), (1, 0));
        drop(second);
        assert_eq!(gate.stats(), (0, 0));
    }

    #[test]
    fn queue_wakes_waiters_in_fifo_order() {
        let gate = SolveGate::new(1, 2);
        let first = gate.acquire().unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));

        let g1 = gate.clone();
        let o1 = order.clone();
        let h1 = std::thread::spawn(move || {
            let _permit = g1.acquire().unwrap();
            o1.lock().unwrap().push(1u8);
        });
        wait_for(&gate, 1, 1);

        let g2 = gate.clone();
        let o2 = order.clone();
        let h2 = std::thread::spawn(move || {
            let _permit = g2.acquire().unwrap();
            o2.lock().unwrap().push(2u8);
        });
        wait_for(&gate, 1, 2);

        drop(first);
        h1.join().unwrap();
        h2.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec![1, 2]);
        assert_eq!(gate.stats(), (0, 0));
    }

    #[test]
    fn zero_queue_limit_rejects_only_while_busy() {
        let gate = SolveGate::new(1, 0);
        let first = gate.acquire().unwrap();
        assert_eq!(gate.acquire().err(), Some("solve queue limit reached"));
        drop(first);
        assert_eq!(gate.stats(), (0, 0));
        let _again = gate.acquire().unwrap();
        assert_eq!(gate.stats(), (1, 0));
    }
}
