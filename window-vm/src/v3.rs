//! reCAPTCHA v3 pure-HTTP flow (PyPasser's anchor -> reload algorithm, ported to
//! recaptcha-v8's wreq transport and cfsolve profiles). Supports the standard `api2`
//! endpoint and the `enterprise` endpoint; each has its own redacted captured template.
//!
//! PyPasser obtains the current render release from `api.js` (or `enterprise.js`),
//! fetches an anchor token, then posts a reload body and extracts `rresp`. We keep that
//! exact request order. The reload body is a captured redacted protobuf template with
//! four dynamic fields:
//!   f1  render version   f2  anchor token   f8  action   f14 sitekey
//!
//! No V8 isolate, audio sidecar, or browser is used on this path. The v2 chain lives in
//! `chain.rs` and is untouched by this module.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context as _, Result};
use rand::Rng as _;
use serde_json::{json, Value};

use crate::protobuf::{self, derive_co};
use crate::transport::Transport;
use crate::window::profile;

const V3_TEMPLATE: &[u8] = include_bytes!("v3_reload_template.bin");
const V3_ENTERPRISE_TEMPLATE: &[u8] = include_bytes!("v3_enterprise_reload_template.bin");
const VERSION_TTL: Duration = Duration::from_secs(3600);
const MAX_ATTEMPTS: u32 = 3;

static VERSION_CACHE: OnceLock<Mutex<HashMap<String, (Instant, String)>>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct V3Opts {
    pub url: String,
    pub sitekey: String,
    pub action: String,
    pub endpoint: String,
    pub profile_id: String,
    pub proxy: Option<String>,
}

#[derive(Debug, Clone)]
pub struct V3Report {
    pub ok: bool,
    pub token: Option<String>,
    pub profile: Option<String>,
    pub version: Option<String>,
    pub endpoint: String,
    pub action: String,
    pub anchor_status: u16,
    pub reload_status: u16,
    pub error: Option<String>,
    pub elapsed_ms: u64,
}

impl V3Report {
    fn new(action: String, endpoint: String) -> Self {
        V3Report {
            ok: false,
            token: None,
            profile: None,
            version: None,
            endpoint,
            action,
            anchor_status: 0,
            reload_status: 0,
            error: None,
            elapsed_ms: 0,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "version": "v3",
            "token": self.token,
            "profile": self.profile,
            "elapsed_ms": self.elapsed_ms,
            "render_version": self.version,
            "endpoint": self.endpoint,
            "action": self.action,
            "anchor": if self.anchor_status == 200 { "ok" } else { "fail" },
            "reload": if self.reload_status == 200 { "ok" } else { "fail" },
            "error": self.error,
        })
    }
}

/// One protobuf field from the template/rebuilt body. For wire type 0, `payload` holds
/// the canonical varint bytes; for wire type 2 it holds the length-delimited value.
#[derive(Debug, Clone)]
struct Field {
    number: u64,
    wire: u8,
    payload: Vec<u8>,
}

fn decode_fields(buf: &[u8]) -> Result<Vec<Field>> {
    let mut fields = Vec::new();
    let mut i = 0usize;
    while i < buf.len() {
        let tag = protobuf::read_varint(buf, &mut i).context("v3 protobuf tag")?;
        let number = tag >> 3;
        let wire = (tag & 7) as u8;
        match wire {
            0 => {
                let start = i;
                protobuf::read_varint(buf, &mut i).context("v3 protobuf varint")?;
                fields.push(Field { number, wire, payload: buf[start..i].to_vec() });
            }
            2 => {
                let len = protobuf::read_varint(buf, &mut i).context("v3 protobuf length")? as usize;
                if i + len > buf.len() {
                    bail!("v3 protobuf field {number}: length {len} overruns body");
                }
                let payload = buf[i..i + len].to_vec();
                i += len;
                fields.push(Field { number, wire, payload });
            }
            other => bail!("v3 protobuf field {number}: unsupported wire type {other}"),
        }
    }
    Ok(fields)
}

fn encode_field(out: &mut Vec<u8>, number: u64, wire: u8, payload: &[u8]) {
    out.extend_from_slice(&protobuf::varint((number << 3) | u64::from(wire)));
    if wire == 2 {
        out.extend_from_slice(&protobuf::varint(payload.len() as u64));
    }
    out.extend_from_slice(payload);
}

fn normalize_endpoint(value: &str) -> Result<&'static str> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "api2" | "standard" | "v3" | "recaptcha-v3" => Ok("api2"),
        "enterprise" | "v3-enterprise" | "enterprise-v3" => Ok("enterprise"),
        other => bail!("unsupported v3 endpoint {other:?} (use api2 or enterprise)"),
    }
}

fn template_for(endpoint: &str) -> Result<&'static [u8]> {
    match endpoint {
        "api2" => Ok(V3_TEMPLATE),
        "enterprise" => Ok(V3_ENTERPRISE_TEMPLATE),
        other => bail!("unsupported v3 endpoint {other:?}"),
    }
}

fn rebuild_reload_body(
    endpoint: &str,
    version: &str,
    anchor_token: &str,
    action: &str,
    sitekey: &str,
) -> Result<Vec<u8>> {
    let template = template_for(endpoint)?;
    let fields = decode_fields(template).context("v3 reload template")?;
    let mut out = Vec::with_capacity(template.len() + anchor_token.len());
    let mut seen = [false; 4];
    for field in fields {
        if field.wire == 2 {
            let replacement: Option<&[u8]> = match field.number {
                1 => Some(version.as_bytes()),
                2 => Some(anchor_token.as_bytes()),
                8 => Some(action.as_bytes()),
                14 => Some(sitekey.as_bytes()),
                _ => None,
            };
            if let Some(value) = replacement {
                match field.number {
                    1 => seen[0] = true,
                    2 => seen[1] = true,
                    8 => seen[2] = true,
                    14 => seen[3] = true,
                    _ => {}
                }
                encode_field(&mut out, field.number, 2, value);
            } else {
                encode_field(&mut out, field.number, field.wire, &field.payload);
            }
        } else {
            encode_field(&mut out, field.number, field.wire, &field.payload);
        }
    }
    if !seen.iter().all(|v| *v) {
        bail!("v3 template is missing one of f1/f2/f8/f14");
    }
    Ok(out)
}

fn template_render_version(template: &[u8]) -> String {
    decode_fields(template)
        .ok()
        .and_then(|fields| {
            fields
                .into_iter()
                .find(|f| f.number == 1 && f.wire == 2)
                .map(|f| String::from_utf8_lossy(&f.payload).to_string())
        })
        .unwrap_or_default()
}

fn pick_release_version(js: &str) -> Option<String> {
    let marker = "releases/";
    let bytes = js.as_bytes();
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = js[pos..].find(marker) {
        let start = pos + rel + marker.len();
        let mut end = start;
        while end < bytes.len()
            && !matches!(bytes[end], b'/' | b'\'' | b'"' | b'\\' | b')')
        {
            end += 1;
        }
        if end > start {
            let version = &js[start..end];
            if let Some(row) = counts.iter_mut().find(|(v, _)| v == version) {
                row.1 += 1;
            } else {
                counts.push((version.to_string(), 1));
            }
        }
        pos = end.max(start + 1);
    }
    let mut best: Option<(String, usize)> = None;
    for (version, count) in counts {
        if best.as_ref().map(|(_, c)| count > *c).unwrap_or(true) {
            best = Some((version, count));
        }
    }
    best.map(|(version, _)| version)
}

async fn fetch_render_version(transport: &Transport, sitekey: &str, endpoint: &str) -> Result<String> {
    let cache_key = format!("{endpoint}:{sitekey}");
    let cache = VERSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some((expires, version)) = guard.get(&cache_key) {
            if *expires > Instant::now() {
                return Ok(version.clone());
            }
        }
    }
    let js_file = if endpoint == "enterprise" { "enterprise.js" } else { "api.js" };
    let url = format!("https://www.google.com/recaptcha/{js_file}?render={sitekey}");
    let resp = transport
        .client
        .get(&url)
        .header("sec-ch-ua", transport.sec_ch_ua.as_str())
        .header("sec-ch-ua-mobile", transport.sec_ch_ua_mobile.as_str())
        .header("sec-ch-ua-platform", transport.sec_ch_ua_platform.as_str())
        .header("user-agent", transport.user_agent.as_str())
        .header("accept", "*/*")
        .header("accept-language", transport.accept_language.as_str())
        .send()
        .await
        .context("api.js request")?;
    let status = resp.status().as_u16();
    let text = resp.text().await.context("api.js body")?;
    if status != 200 {
        bail!("api.js HTTP {status}");
    }
    let version = pick_release_version(&text).ok_or_else(|| anyhow!("api.js has no releases/<version>"))?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cache_key, (Instant::now() + VERSION_TTL, version.clone()));
    }
    Ok(version)
}

fn extract_anchor_token(html: &str) -> Option<String> {
    let marker = "\"recaptcha-token\" value=\"";
    let start = html.find(marker)? + marker.len();
    let rest = &html[start..];
    let end = rest.find('"')?;
    let token = &rest[..end];
    if token.is_empty() { None } else { Some(token.to_string()) }
}

fn extract_rresp_token(text: &str) -> Option<String> {
    let stripped = text.strip_prefix(")]}'").unwrap_or(text).trim_start_matches('\n').trim_start_matches('\r');
    let value: Value = serde_json::from_str(stripped).ok()?;
    let arr = value.as_array()?;
    if arr.first().and_then(Value::as_str) != Some("rresp") {
        return None;
    }
    let token = arr.get(1).and_then(Value::as_str)?;
    if token.is_empty() { None } else { Some(token.to_string()) }
}

struct AttemptFailure {
    detail: String,
    anchor_status: u16,
    reload_status: u16,
}

impl AttemptFailure {
    fn at(detail: impl Into<String>, anchor_status: u16, reload_status: u16) -> Self {
        AttemptFailure { detail: detail.into(), anchor_status, reload_status }
    }
}

async fn attempt_once(
    transport: &Transport,
    opts: &V3Opts,
    version: &str,
) -> Result<(String, u16, u16), AttemptFailure> {
    let co = derive_co(&opts.url)
        .map_err(|e| AttemptFailure::at(format!("invalid page url: {e}"), 0, 0))?;
    let cb = format!(
        "{:013}",
        rand::thread_rng().gen_range(10u64.pow(12)..10u64.pow(13))
    );
    let segment = if opts.endpoint == "enterprise" { "enterprise" } else { "api2" };
    let anchor_url = format!(
        "https://www.google.com/recaptcha/{segment}/anchor?ar=1&k={}&co={co}&hl=en&v={version}&size=invisible&anchor-ms=20000&execute-ms=30000&ovv=CADq00gF&cb={cb}",
        opts.sitekey
    );
    let anchor_resp = transport
        .client
        .get(&anchor_url)
        .header("sec-ch-ua", transport.sec_ch_ua.as_str())
        .header("sec-ch-ua-mobile", transport.sec_ch_ua_mobile.as_str())
        .header("sec-ch-ua-platform", transport.sec_ch_ua_platform.as_str())
        .header("upgrade-insecure-requests", "1")
        .header("user-agent", transport.user_agent.as_str())
        .header("accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
        .header("accept-language", transport.accept_language.as_str())
        .send()
        .await
        .map_err(|e| AttemptFailure::at(format!("anchor request failed: {e}"), 0, 0))?;
    let anchor_status = anchor_resp.status().as_u16();
    let anchor_text = anchor_resp
        .text()
        .await
        .map_err(|e| AttemptFailure::at(format!("anchor body failed: {e}"), anchor_status, 0))?;
    if anchor_status != 200 {
        return Err(AttemptFailure::at(format!("anchor HTTP {anchor_status}"), anchor_status, 0));
    }
    let anchor_token = extract_anchor_token(&anchor_text)
        .ok_or_else(|| AttemptFailure::at("anchor response has no recaptcha-token", anchor_status, 0))?;
    let body = rebuild_reload_body(&opts.endpoint, version, &anchor_token, &opts.action, &opts.sitekey)
        .map_err(|e| AttemptFailure::at(format!("reload body build failed: {e}"), anchor_status, 0))?;

    let reload_url = format!("https://www.google.com/recaptcha/{segment}/reload?k={}", opts.sitekey);
    let reload_resp = transport
        .client
        .post(&reload_url)
        .header("sec-ch-ua", transport.sec_ch_ua.as_str())
        .header("sec-ch-ua-mobile", transport.sec_ch_ua_mobile.as_str())
        .header("sec-ch-ua-platform", transport.sec_ch_ua_platform.as_str())
        .header("accept", "*/*")
        .header("content-type", "application/x-protobuffer")
        .header("origin", "https://www.google.com")
        .header("referer", anchor_url.as_str())
        .header("user-agent", transport.user_agent.as_str())
        .header("accept-language", transport.accept_language.as_str())
        .body(body)
        .send()
        .await
        .map_err(|e| AttemptFailure::at(format!("reload request failed: {e}"), anchor_status, 0))?;
    let reload_status = reload_resp.status().as_u16();
    let reload_text = reload_resp
        .text()
        .await
        .map_err(|e| AttemptFailure::at(format!("reload body failed: {e}"), anchor_status, reload_status))?;
    if reload_status != 200 {
        return Err(AttemptFailure::at(
            format!("reload HTTP {reload_status}"),
            anchor_status,
            reload_status,
        ));
    }
    let token = extract_rresp_token(&reload_text).ok_or_else(|| {
        let snippet: String = reload_text.chars().take(160).collect();
        AttemptFailure::at(format!("reload response has no rresp: {snippet}"), anchor_status, reload_status)
    })?;
    Ok((token, anchor_status, reload_status))
}

/// Run the v3 anchor -> reload flow and return a JSON-ready report.
pub async fn solve(mut opts: V3Opts) -> V3Report {
    let t0 = Instant::now();
    let endpoint = match normalize_endpoint(&opts.endpoint) {
        Ok(endpoint) => endpoint.to_string(),
        Err(e) => {
            let mut rep = V3Report::new(opts.action.clone(), opts.endpoint.clone());
            rep.error = Some(e.to_string());
            rep.elapsed_ms = t0.elapsed().as_millis() as u64;
            return rep;
        }
    };
    opts.endpoint = endpoint.clone();
    let mut rep = V3Report::new(opts.action.clone(), endpoint.clone());
    let wroot = match crate::chain::project_root() {
        Some(root) => root.join("window"),
        None => {
            rep.error = Some("project_root_missing".into());
            rep.elapsed_ms = t0.elapsed().as_millis() as u64;
            return rep;
        }
    };
    let (prof, fallback) = match profile::load_with_fallback(&wroot, &opts.profile_id) {
        Ok((prof, fallback)) => (prof, fallback),
        Err(e) => {
            rep.error = Some(format!("profile_failed: {e}"));
            rep.elapsed_ms = t0.elapsed().as_millis() as u64;
            return rep;
        }
    };
    if let Some(from) = &fallback {
        eprintln!("[v3] profile {from} failed validation — falling back to {}", prof.id);
    }
    rep.profile = Some(prof.id.clone());

    let mut last_failure = AttemptFailure::at("v3 solve did not start", 0, 0);
    for attempt in 1..=MAX_ATTEMPTS {
        let transport = match Transport::build_with_proxy(&prof, opts.proxy.as_deref()) {
            Ok(t) => t,
            Err(e) => {
                rep.error = Some(format!("transport_failed: {e}"));
                rep.elapsed_ms = t0.elapsed().as_millis() as u64;
                return rep;
            }
        };
        let version = match fetch_render_version(&transport, &opts.sitekey, &opts.endpoint).await {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[v3] render version fetch failed ({e}) — using template fallback");
                let template = template_for(&opts.endpoint).unwrap_or(V3_TEMPLATE);
                template_render_version(template)
            }
        };
        rep.version = Some(version.clone());
        match attempt_once(&transport, &opts, &version).await {
            Ok((token, anchor_status, reload_status)) => {
                rep.ok = true;
                rep.token = Some(token);
                rep.anchor_status = anchor_status;
                rep.reload_status = reload_status;
                rep.elapsed_ms = t0.elapsed().as_millis() as u64;
                return rep;
            }
            Err(failure) => {
                eprintln!(
                    "[v3] attempt {attempt}/{MAX_ATTEMPTS} failed (anchor={} reload={}): {}",
                    failure.anchor_status, failure.reload_status, failure.detail
                );
                last_failure = failure;
                if attempt < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_millis(500 * u64::from(attempt))).await;
                }
            }
        }
    }
    rep.anchor_status = last_failure.anchor_status;
    rep.reload_status = last_failure.reload_status;
    rep.error = Some(last_failure.detail);
    rep.elapsed_ms = t0.elapsed().as_millis() as u64;
    rep
}

/// Offline checks for both embedded v3 reload templates. Called by `--selftest`.
pub fn selftest() -> Result<String> {
    let version = "selftest_render_version";
    let token = "SELFTEST_ANCHOR_TOKEN";
    let action = "demo_action";
    let mut details = Vec::new();
    for (endpoint, sitekey) in [
        ("api2", protobuf::DEMO_SITEKEY),
        ("enterprise", "6Lel38UnAAAAAMRwKj9qLH2Ws4Tf2uTDQCyfgR6b"),
    ] {
        let template = template_for(endpoint)?;
        let template_fields = decode_fields(template).context("v3 template decode")?;
        let expected_count = template_fields.len();
        if expected_count < 10 {
            bail!("{endpoint}: template has only {expected_count} fields");
        }
        let body = rebuild_reload_body(endpoint, version, token, action, sitekey)?;
        let fields = decode_fields(&body)?;
        if fields.len() != expected_count {
            bail!("{endpoint}: rebuilt field count {} != {}", fields.len(), expected_count);
        }
        let get = |number: u64| -> Result<&[u8]> {
            fields
                .iter()
                .find(|f| f.number == number && f.wire == 2)
                .map(|f| f.payload.as_slice())
                .ok_or_else(|| anyhow!("missing f{number}"))
        };
        if get(1)? != version.as_bytes()
            || get(2)? != token.as_bytes()
            || get(8)? != action.as_bytes()
            || get(14)? != sitekey.as_bytes()
        {
            bail!("{endpoint}: dynamic fields were not replaced");
        }
        let original_16 = template_fields
            .iter()
            .find(|f| f.number == 16)
            .map(|f| f.payload.clone())
            .ok_or_else(|| anyhow!("{endpoint}: template missing f16"))?;
        let original_22 = template_fields
            .iter()
            .find(|f| f.number == 22)
            .map(|f| f.payload.clone())
            .ok_or_else(|| anyhow!("{endpoint}: template missing f22"))?;
        if get(16)? != original_16.as_slice() || get(22)? != original_22.as_slice() {
            bail!("{endpoint}: static template fields changed");
        }
        if template_render_version(template).is_empty() {
            bail!("{endpoint}: template fallback render version is empty");
        }
        details.push(format!("{endpoint} {} bytes/{} fields", body.len(), fields.len()));
    }
    Ok(format!("{}; dynamic f1/f2/f8/f14", details.join("; ")))
}
