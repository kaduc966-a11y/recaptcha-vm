//! Captured BotGuard VM execution facade (mirrors cfsolve's boot/feed/invoke split),
//! realized on V8 with one isolate per solve and no browser process.
//!
//! Each `bc.txt`'s first 3 chars name the program entry ("wJo" → botguard.wJo_,
//! "IJO" → botguard.IJO_); botguard.bg routes through it. `bg` returns {invoke, pe};
//! the token is either the sync return of invoke or delivered asynchronously to the
//! collector callback. `botguard.a` is the full-surface fallback entry.

use std::sync::Arc;

use serde::Serialize;

use crate::engine;
use crate::window::clock::Clock;

#[derive(Debug, Serialize, Default)]
pub struct VmOutcome {
    pub bgdata: Option<String>,
    pub errors: Vec<String>,
    pub notes: Vec<String>,
    pub prefix: String,
    pub booted: bool,
    pub timer_execs: usize,
}

const MAX_DRAIN_PASSES: usize = 50;
const MAX_DRAIN_EXECS: usize = 20_000;

pub fn run_vm(folder: &std::path::Path, vm_name: &str, clock: &Arc<Clock>) -> anyhow::Result<VmOutcome> {
    let folder = folder.to_path_buf();
    let vm_name = vm_name.to_string();
    let clock = clock.clone();
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || run_vm_inner(&folder, &vm_name, &clock))
        .expect("spawn the VM thread")
        .join()
        .map_err(|e| anyhow::anyhow!("VM thread panicked: {e:?}"))?
}

/// The --emit contract face (solve_service.py): explicit vm.js/bc.txt paths.
pub fn run_vm_at(
    vm_js_path: &std::path::Path,
    bc_path: &std::path::Path,
    clock: &Arc<Clock>,
) -> anyhow::Result<VmOutcome> {
    let vm_js_path = vm_js_path.to_path_buf();
    let bc_path = bc_path.to_path_buf();
    let clock = clock.clone();
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let vm_js = std::fs::read_to_string(&vm_js_path)
                .map_err(|e| anyhow::anyhow!("vm.js unreadable ({}): {e}", vm_js_path.display()))?;
            let bc = std::fs::read_to_string(&bc_path)
                .map_err(|e| anyhow::anyhow!("bc.txt unreadable ({}): {e}", bc_path.display()))?
                .trim()
                .to_string();
            run_vm_program(vm_js, bc, clock)
        })
        .expect("spawn the VM thread")
        .join()
        .map_err(|e| anyhow::anyhow!("VM thread panicked: {e:?}"))?
}

fn run_vm_inner(folder: &std::path::Path, vm_name: &str, clock: &Arc<Clock>) -> anyhow::Result<VmOutcome> {
    let vm_dir = folder.join("assets").join("vm").join(vm_name);
    let vm_js = std::fs::read_to_string(vm_dir.join("vm.js"))
        .map_err(|e| anyhow::anyhow!("vm.js unreadable ({}): {e}", vm_dir.join("vm.js").display()))?;
    let bc = std::fs::read_to_string(vm_dir.join("bc.txt"))
        .map_err(|e| anyhow::anyhow!("bc.txt unreadable ({}): {e}", vm_dir.join("bc.txt").display()))?
        .trim()
        .to_string();
    run_vm_program(vm_js, bc, clock.clone())
}

fn run_vm_program(vm_js: String, bc: String, clock: Arc<Clock>) -> anyhow::Result<VmOutcome> {
    let prefix = format!("{}_", &bc[..3.min(bc.len())]);
    let mut isolate = engine::new_isolate();
    let isolate = &mut isolate;
    v8::scope!(let scope, isolate);
    let context = v8::Context::new(scope, Default::default());
    let scope = &mut v8::ContextScope::new(scope, context);

    let mut out = VmOutcome {
        prefix,
        ..Default::default()
    };
    let result = run_v8(scope, &mut out, &vm_js, &bc, &clock);
    engine::end_host();
    result?;
    Ok(out)
}

fn run_v8<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    out: &mut VmOutcome,
    vm_js: &str,
    bc: &str,
    clock: &Arc<Clock>,
) -> anyhow::Result<()> {
    engine::boot(scope, clock)?;
    engine::eval_script(scope, "vm.js", vm_js)?;
    out.booted = true;

    let global = scope.get_current_context().global(scope);
    let botguard_val = engine::get_property(scope, global, "botguard")
        .map_err(|e| anyhow::anyhow!("boot: {e}"))?;
    let botguard = v8::Local::<v8::Object>::try_from(botguard_val)
        .map_err(|_| anyhow::anyhow!("boot: botguard is not an object"))?;

    let m = engine::get_property(scope, botguard, "m")?
        .int32_value(scope)
        .unwrap_or(-1);
    if m != 41 {
        anyhow::bail!("boot: botguard.m !== 41 ({m})");
    }

    let program_name = out.prefix.trim_end_matches('_');
    let _ = program_name;
    let handler = engine::get_property(scope, botguard, &out.prefix)
        .map_err(|e| anyhow::anyhow!("read botguard.{}: {e}", out.prefix))?;
    if !handler.is_function() {
        anyhow::bail!("boot: botguard.{} is not a function (handler arity)", out.prefix);
    }

    let env_fn = engine::env_function(scope)
        .ok_or_else(|| anyhow::anyhow!("create env function"))?;
    let collector_fn = engine::collector_function(scope)
        .ok_or_else(|| anyhow::anyhow!("create collector function"))?;
    let timing_fn = engine::noop_function(scope)
        .ok_or_else(|| anyhow::anyhow!("create timing function"))?;

    let two_elem = engine::eval_script(scope, "twoElem", "[(function(){}),(function(){})]")?
        .ok_or_else(|| anyhow::anyhow!("build twoElem: no value"))?;
    let bc_val: v8::Local<v8::Value> = v8::String::new(scope, bc)
        .ok_or_else(|| anyhow::anyhow!("bc string allocation"))?
        .into();
    let cfg_json: v8::Local<v8::Value> = v8::String::new(scope, "{\"t\":30000}")
        .expect("cfg string")
        .into();
    let undefined: v8::Local<v8::Value> = v8::undefined(scope).into();
    let null: v8::Local<v8::Value> = v8::null(scope).into();
    let empty: v8::Local<v8::Value> = v8::String::new(scope, "").expect("empty string").into();

    let bg_args: Vec<v8::Local<v8::Value>> = vec![
        bc_val,
        env_fn.into(),
        undefined,
        undefined,
        timing_fn.into(),
        two_elem,
        cfg_json,
        undefined,
    ];

    // Entry 1 — botguard.bg (the registered program face).
    let bg_val = engine::get_property(scope, botguard, "bg")?;
    let bg_fn = v8::Local::<v8::Function>::try_from(bg_val)
        .map_err(|_| anyhow::anyhow!("boot: botguard.bg is not a function"))?;
    match engine::call_function(scope, bg_fn, botguard.into(), &bg_args) {
        Ok(Some(prog_val)) => {
            if let Ok(prog_obj) = v8::Local::<v8::Object>::try_from(prog_val) {
                match engine::get_property(scope, prog_obj, "invoke")
                    .ok()
                    .and_then(|value| v8::Local::<v8::Function>::try_from(value).ok())
                {
                    Some(invoke_fn) => {
                        let recv: v8::Local<v8::Value> = v8::undefined(scope).into();
                        let sync_args = [null, undefined, empty];
                        match engine::call_function(scope, invoke_fn, recv, &sync_args) {
                            Ok(Some(tok)) => observe_sync_token(scope, tok, out),
                            Ok(None) => {}
                            Err(error) => out.errors.push(format!("invoke-sync: {error}")),
                        }
                        if out.bgdata.is_none() {
                            engine::reset_delivered();
                            let async_args = [collector_fn.into(), v8::Boolean::new(scope, true).into(), empty];
                            if let Err(error) = engine::call_function(scope, invoke_fn, recv, &async_args) {
                                out.errors.push(format!("invoke-async: {error}"));
                            }
                            drain_for_token(scope, out);
                        }
                        if out.bgdata.is_none() {
                            out.notes.push("bg entry: no \"!\" token after sync + async with drained waits".into());
                        }
                    }
                    None => {
                        out.notes.push("bg entry returned no invoke() function".into());
                        out.errors.push("vm_handler_arity: bg returned no invoke()".into());
                    }
                }
            } else if !prog_val.is_undefined() && !prog_val.is_null() {
                out.notes.push("bg entry returned a non-object".into());
            }
        }
        Ok(None) => {}
        Err(error) => out.errors.push(format!("bg entry: {error}")),
    }

    // Entry 2 — the full-surface `a` entry.
    if out.bgdata.is_none() {
        let a_val = engine::get_property(scope, botguard, "a")?;
        let a_fn = v8::Local::<v8::Function>::try_from(a_val)
            .map_err(|_| anyhow::anyhow!("boot: botguard.a is not a function"))?;
        match engine::call_function(scope, a_fn, botguard.into(), &bg_args) {
            Ok(Some(inst_val)) => {
                let invoke = if let Ok(inst_obj) = v8::Local::<v8::Object>::try_from(inst_val) {
                    if inst_val.is_array() {
                        let index = v8::Integer::new(scope, 0);
                        inst_obj.get(scope, index.into())
                    } else {
                        engine::get_property(scope, inst_obj, "invoke").ok()
                    }
                } else {
                    None
                };
                match invoke.and_then(|value| v8::Local::<v8::Function>::try_from(value).ok()) {
                    Some(invoke_fn) => {
                        let recv: v8::Local<v8::Value> = v8::undefined(scope).into();
                        engine::reset_delivered();
                        let args = [collector_fn.into()];
                        match engine::call_function(scope, invoke_fn, recv, &args) {
                            Ok(Some(tok)) => observe_sync_token(scope, tok, out),
                            Ok(None) => {}
                            Err(error) => out.errors.push(format!("a-invoke: {error}")),
                        }
                        if out.bgdata.is_none() {
                            drain_for_token(scope, out);
                        }
                        if out.bgdata.is_none() {
                            out.notes.push("a entry: no \"!\" token after sync + drained waits".into());
                        }
                    }
                    None => {
                        out.notes.push("a entry returned no invocable function".into());
                        out.errors.push("vm_handler_arity: a entry returned no invoke".into());
                    }
                }
            }
            Ok(None) => {}
            Err(error) => out.errors.push(format!("a entry: {error}")),
        }
    }

    let drained = engine::drain(scope, MAX_DRAIN_EXECS);
    out.timer_execs += drained;
    Ok(())
}

fn observe_sync_token<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    tok: v8::Local<'s, v8::Value>,
    out: &mut VmOutcome,
) {
    if tok.is_string() {
        if let Ok(text) = v8::Local::<v8::String>::try_from(tok) {
            let text = text.to_rust_string_lossy(scope);
            if text.starts_with('!') {
                out.bgdata = Some(text);
            } else if text.starts_with("E:") {
                out.errors.push(format!("vm-internal: {}", &text[..text.len().min(120)]));
                out.notes.push(format!(
                    "sync invoke returned the VM error string ({})",
                    &text[..text.len().min(60)]
                ));
            } else {
                out.notes.push(format!("sync invoke returned a string (len {})", text.len()));
            }
        }
    } else if !tok.is_undefined() && !tok.is_null() {
        out.notes.push("sync invoke returned a non-string".into());
    }
}

fn drain_for_token<'s>(scope: &mut v8::PinScope<'s, '_>, out: &mut VmOutcome) {
    for _ in 0..MAX_DRAIN_PASSES {
        if out.bgdata.is_some() {
            break;
        }
        let executed = engine::drain(scope, MAX_DRAIN_EXECS);
        out.timer_execs += executed;
        if out.bgdata.is_none() {
            if let Some(delivered) = engine::take_delivered() {
                out.bgdata = Some(delivered);
            }
        }
        if executed == 0 {
            break;
        }
    }
}
