//! Minimal V8 host for the captured BotGuard VM (same v8 crate family as cfsolve-v8).
//!
//! The sandbox mirrors the node:vm reference exactly:
//! - the realm global is `window`/`self`; the IIFE runs `.call(window)`.
//! - `document = { hidden:false, readyState:'complete', addEventListener(){}, … }`.
//! - `performance = { timeOrigin, timing:{navigationStart}, now() }` over the real
//!   quantized Clock; no other browser APIs are exposed (lightweight by construction).
//! - host `setTimeout`/`setImmediate`/`clearTimeout`/`clearImmediate` feed a plain FIFO
//!   drained between phases (requestIdleCallback stays absent so setImmediate wins).
//! - lenient `atob` / `btoa` match node Buffer byte semantics; V8 intrinsics are never
//!   wrapped or proxied (the VM's integrity traps depend on the native functions).

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use crate::window::clock::Clock;

struct TimerEntry {
    id: u64,
    callback: v8::Global<v8::Function>,
    args: Vec<v8::Global<v8::Value>>,
}

#[derive(Default)]
struct Host {
    clock: Option<Arc<Clock>>,
    next_id: u64,
    pending: VecDeque<TimerEntry>,
    cancelled: HashSet<u64>,
    delivered: Option<String>,
}

thread_local! {
    static HOST: RefCell<Host> = RefCell::new(Host::default());
}

/// One process-wide V8 platform. Isolates remain per solve/thread.
static PLATFORM: OnceLock<v8::SharedRef<v8::Platform>> = OnceLock::new();
static INIT: OnceLock<()> = OnceLock::new();

/// Small-footprint V8 defaults: interpreter only, single-threaded GC, modest heaps.
const V8_FLAGS: &str = "--no-turbofan --single-threaded-gc --min-semi-space-size=2 --max-semi-space-size=8 --initial-old-space-size=16 --max-old-space-size=128 --js-iterator-includes --js-iterator-join --js-joint-iteration";

pub fn init() {
    INIT.get_or_init(|| {
        v8::V8::set_flags_from_string("--no-freeze-flags-after-init");
        v8::V8::set_flags_from_string(V8_FLAGS);
        let platform = v8::new_default_platform(0, false).make_shared();
        let _ = PLATFORM.set(platform.clone());
        v8::V8::initialize_platform(platform);
        v8::V8::initialize();
    });
}

pub fn new_isolate() -> v8::OwnedIsolate {
    init();
    let mut isolate = v8::Isolate::new(v8::CreateParams::default().heap_limits(2 << 20, 128 << 20));
    isolate.set_microtasks_policy(v8::MicrotasksPolicy::Auto);
    isolate
}

fn v8_str<'s>(scope: &v8::PinScope<'s, '_, ()>, text: &str) -> v8::Local<'s, v8::String> {
    v8::String::new(scope, text).expect("V8 string allocation")
}

fn define_global<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    global: v8::Local<'s, v8::Object>,
    name: &str,
    function: v8::Local<'s, v8::Function>,
) -> anyhow::Result<()> {
    let key = v8_str(scope, name);
    global
        .set(scope, key.into(), function.into())
        .ok_or_else(|| anyhow::anyhow!("set global {name}"))?;
    Ok(())
}

// ── timers ────────────────────────────────────────────────────────────────────────────

fn schedule<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    let Ok(callback) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        rv.set_int32(0);
        return;
    };
    let mut kept = Vec::new();
    for index in 1..args.length() {
        kept.push(v8::Global::new(scope, args.get(index)));
    }
    let id = HOST.with(|host| {
        let mut host = host.borrow_mut();
        host.next_id += 1;
        let id = host.next_id;
        host.pending.push_back(TimerEntry {
            id,
            callback: v8::Global::new(scope, callback),
            args: kept,
        });
        id
    });
    rv.set_int32(id as i32);
}

fn native_set_timeout<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    rv: v8::ReturnValue<'s, v8::Value>,
) {
    schedule(scope, args, rv);
}

fn native_set_immediate<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    rv: v8::ReturnValue<'s, v8::Value>,
) {
    schedule(scope, args, rv);
}

fn cancel<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    let id = args.get(0).int32_value(scope).unwrap_or(0).max(0) as u64;
    if id != 0 {
        HOST.with(|host| {
            host.borrow_mut().cancelled.insert(id);
        });
    }
    rv.set_undefined();
}

fn native_clear_timeout<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    rv: v8::ReturnValue<'s, v8::Value>,
) {
    cancel(scope, args, rv);
}

fn native_clear_immediate<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    rv: v8::ReturnValue<'s, v8::Value>,
) {
    cancel(scope, args, rv);
}

/// Drain queued timers/microtasks until empty or `max_execs`; returns callbacks executed.
pub fn drain(scope: &mut v8::PinScope<'_, '_>, max_execs: usize) -> usize {
    let mut executed = 0usize;
    loop {
        let next = HOST.with(|host| {
            let mut host = host.borrow_mut();
            loop {
                match host.pending.pop_front() {
                    None => return None,
                    Some(entry) => {
                        if host.cancelled.remove(&entry.id) {
                            continue;
                        }
                        return Some(entry);
                    }
                }
            }
        });
        let Some(entry) = next else { break };
        let callback = v8::Local::new(scope, &entry.callback);
        let args: Vec<v8::Local<v8::Value>> = entry
            .args
            .iter()
            .map(|arg| v8::Local::new(scope, arg))
            .collect();
        let recv: v8::Local<v8::Value> = v8::undefined(scope).into();
        {
            v8::tc_scope!(let tc, scope);
            let _ = callback.call(tc, recv, &args);
        }
        scope.perform_microtask_checkpoint();
        executed += 1;
        if executed >= max_execs {
            break;
        }
    }
    executed
}

// ── base64 (node Buffer.from semantics) ──────────────────────────────────────────────

fn b64_sextet(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decode like node's `Buffer.from(s, 'base64')`: whitespace ignored, invalid chars
/// skipped, quads emitted as they complete, dangling 2/3-char tails yield 1/2 bytes.
pub fn lenient_base64_decode(s: &str) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(s.len() / 4 * 3);
    let mut quad = [0u32; 4];
    let mut qi = 0usize;
    let mut pads = 0usize;
    for ch in s.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if ch == '=' {
            quad[qi] = 0;
            qi += 1;
            pads += 1;
        } else if let Some(v) = b64_sextet(ch as u8) {
            if pads > 0 {
                continue;
            }
            quad[qi] = v;
            qi += 1;
        } else {
            continue;
        }
        if qi == 4 {
            out.push(((quad[0] << 2 | quad[1] >> 4) & 0xff) as u8);
            if pads < 2 {
                out.push(((quad[1] << 4 | quad[2] >> 2) & 0xff) as u8);
            }
            if pads < 1 {
                out.push(((quad[2] << 6 | quad[3]) & 0xff) as u8);
            }
            qi = 0;
            pads = 0;
        }
    }
    let valid = qi.saturating_sub(pads);
    if valid >= 2 {
        out.push(((quad[0] << 2 | quad[1] >> 4) & 0xff) as u8);
    }
    if valid >= 3 {
        out.push(((quad[1] << 4 | quad[2] >> 2) & 0xff) as u8);
    }
    out
}

/// Encode a latin-1 (byte-per-char) string — node `Buffer.from(s,'binary').toString('base64')`.
pub fn btoa_bin(s: &str) -> String {
    use base64::Engine as _;
    let bytes: Vec<u8> = s.chars().map(|c| u32::from(c) as u8).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn latin1_from_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

fn native_atob<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    let Some(text) = args.get(0).to_string(scope) else {
        rv.set_undefined();
        return;
    };
    let text = text.to_rust_string_lossy(scope);
    let decoded = latin1_from_bytes(&lenient_base64_decode(&text));
    rv.set(v8_str(scope, &decoded).into());
}

fn native_btoa<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    let Some(text) = args.get(0).to_string(scope) else {
        rv.set_undefined();
        return;
    };
    let text = text.to_rust_string_lossy(scope);
    rv.set(v8_str(scope, &btoa_bin(&text)).into());
}

// ── VM observation hooks ─────────────────────────────────────────────────────────────

fn native_clock_now<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    _args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    let now = HOST.with(|host| host.borrow().clock.as_ref().map(|clock| clock.now()).unwrap_or(0.0));
    rv.set_double(now);
}

fn native_env<'s, 'i>(
    _scope: &mut v8::PinScope<'s, 'i>,
    _args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    rv.set_undefined();
}

fn native_collector<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    let value = args.get(0);
    if value.is_string() {
        if let Ok(text) = v8::Local::<v8::String>::try_from(value) {
            let text = text.to_rust_string_lossy(scope);
            if text.starts_with('!') {
                HOST.with(|host| host.borrow_mut().delivered = Some(text));
            }
        }
    }
    rv.set_undefined();
}

fn native_noop<'s, 'i>(
    _scope: &mut v8::PinScope<'s, 'i>,
    _args: v8::FunctionCallbackArguments<'s>,
    mut rv: v8::ReturnValue<'s, v8::Value>,
) {
    rv.set_undefined();
}

pub fn reset_delivered() {
    HOST.with(|host| host.borrow_mut().delivered = None);
}

pub fn take_delivered() -> Option<String> {
    HOST.with(|host| host.borrow_mut().delivered.take())
}

pub fn collector_function<'s>(scope: &mut v8::PinScope<'s, '_>) -> Option<v8::Local<'s, v8::Function>> {
    v8::Function::new(scope, native_collector)
}

pub fn noop_function<'s>(scope: &mut v8::PinScope<'s, '_>) -> Option<v8::Local<'s, v8::Function>> {
    v8::Function::new(scope, native_noop)
}

pub fn env_function<'s>(scope: &mut v8::PinScope<'s, '_>) -> Option<v8::Local<'s, v8::Function>> {
    v8::Function::new(scope, native_env)
}

// ── script eval + clean teardown ─────────────────────────────────────────────────────

pub fn eval_script<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    source: &str,
) -> anyhow::Result<Option<v8::Local<'s, v8::Value>>> {
    let Some(code) = v8::String::new(scope, source) else {
        anyhow::bail!("{name}: source exceeds V8 string limit");
    };
    let resource = v8_str(scope, name);
    v8::tc_scope!(let tc, scope);
    let origin = v8::ScriptOrigin::new(tc, resource.into(), 1, 0, false, -1, None, false, false, false, None);
    let Some(script) = v8::Script::compile(tc, code, Some(&origin)) else {
        let detail = tc
            .exception()
            .map(|exception| exception.to_rust_string_lossy(tc))
            .unwrap_or_else(|| "compile failed".into());
        anyhow::bail!("{name}: {detail}");
    };
    match script.run(tc) {
        Some(value) => Ok(Some(v8::Local::new(tc, value))),
        None => {
            let detail = tc
                .exception()
                .map(|exception| exception.to_rust_string_lossy(tc))
                .unwrap_or_else(|| "exception".into());
            eprintln!("[js] eval {name} failed: {detail}");
            anyhow::bail!("{name}: {detail}")
        }
    }
}

pub fn call_function<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    function: v8::Local<'s, v8::Function>,
    recv: v8::Local<'s, v8::Value>,
    args: &[v8::Local<'s, v8::Value>],
) -> Result<Option<v8::Local<'s, v8::Value>>, String> {
    v8::tc_scope!(let tc, scope);
    match function.call(tc, recv, args) {
        Some(value) => Ok(Some(v8::Local::new(tc, value))),
        None => Err(tc
            .exception()
            .map(|exception| exception.to_rust_string_lossy(tc))
            .unwrap_or_else(|| "JavaScript exception".into())),
    }
}

pub fn get_property<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    object: v8::Local<'s, v8::Object>,
    name: &str,
) -> anyhow::Result<v8::Local<'s, v8::Value>> {
    let key = v8_str(scope, name);
    object
        .get(scope, key.into())
        .ok_or_else(|| anyhow::anyhow!("property {name} lookup failed"))
}

pub fn boot<'s>(scope: &mut v8::PinScope<'s, '_>, clock: &Arc<Clock>) -> anyhow::Result<()> {
    HOST.with(|host| {
        *host.borrow_mut() = Host {
            clock: Some(clock.clone()),
            ..Default::default()
        };
    });

    let global = scope.get_current_context().global(scope);
    let f = v8::Function::new(scope, native_set_timeout).expect("setTimeout");
    define_global(scope, global, "setTimeout", f)?;
    let f = v8::Function::new(scope, native_set_immediate).expect("setImmediate");
    define_global(scope, global, "setImmediate", f)?;
    let f = v8::Function::new(scope, native_clear_timeout).expect("clearTimeout");
    define_global(scope, global, "clearTimeout", f)?;
    let f = v8::Function::new(scope, native_clear_immediate).expect("clearImmediate");
    define_global(scope, global, "clearImmediate", f)?;
    let f = v8::Function::new(scope, native_atob).expect("atob");
    define_global(scope, global, "atob", f)?;
    let f = v8::Function::new(scope, native_btoa).expect("btoa");
    define_global(scope, global, "btoa", f)?;
    let f = v8::Function::new(scope, native_clock_now).expect("clock");
    define_global(scope, global, "__clock_now_ms", f)?;

    let t0 = clock.time_origin();
    eval_script(
        scope,
        "sandbox-bootstrap",
        &format!(
            r#"
        globalThis.window = globalThis;
        globalThis.self = globalThis;
        globalThis.document = {{
            hidden: false,
            readyState: 'complete',
            addEventListener: function () {{}},
            removeEventListener: function () {{}},
        }};
        globalThis.performance = {{
            timeOrigin: {t0},
            timing: {{ navigationStart: {t0} }},
            now: __clock_now_ms,
        }};
        "#
        ),
    )
    .map_err(|e| anyhow::anyhow!("sandbox bootstrap: {e}"))?;
    Ok(())
}

/// Drop every V8 handle the host holds while the isolate is still alive.
pub fn end_host() {
    HOST.with(|host| {
        *host.borrow_mut() = Host::default();
    });
}
