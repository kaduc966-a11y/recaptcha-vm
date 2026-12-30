# recaptcha-v8

Lightweight **request-based reCAPTCHA solver** with two independent paths:

- **v2 (existing chain)**: runs the captured BotGuard VM in **V8** (`v8` 152.2.0, the
  same crate family as [cfsolve-v8](https://github.com/AzureAbalone/cfsolve-v8)), replays
  Google's anchor → reload → challenge → userverify chain over a Chrome-impersonating
  **wreq/BoringSSL** client, transcribes the audio challenge with a persistent Python
  ASR sidecar (Parakeet TDT v2 + Whisper vote), and returns a `g-recaptcha-response` token.
- **v3 (pure HTTP)**: ports PyPasser's anchor → reload flow — refresh the render version
  from `api.js`/`enterprise.js`, fetch the anchor token, POST a reload protobuf built from
  a redacted per-endpoint capture, and return the `rresp` token. Standard (`api2`) and
  Enterprise (`enterprise`) are both supported. No V8, audio sidecar, or browser is
  involved. The v2 chain above is untouched by this path.

No Chrome, no Selenium, no WebDriver on either path.

- **V8 isolate per solve**, minimal host shim (no DOM/browser surface, no Boa, no bundled
  widget-sandbox assets), single-threaded GC, interpreter-only small heaps.
- **Three browser profiles ported from cfsolve-v8**: `mac`, `win`, `linux` under
  `window/profiles/`. The selected profile drives the wire UA, UA-CH headers, locale, screen
  dimensions and the VM probe serialization; wreq supplies its matching Chrome TLS/HTTP2
  preset (`chrome_149` for the cfsolve profiles).
- **Audio transcription sidecar**: one long-lived Python worker per model (model loaded once,
  reused across rounds and server requests). Default primary is **NVIDIA Parakeet TDT 0.6B
  v2** via `sherpa-onnx` (~1 s/clip), checked against a fast `small.en` Whisper decoding;
  clips where the two engines disagree are re-rolled before spending a userverify attempt.
- **CLI and HTTP server**: `window-vm solve ...` keeps the original `RC_SOLVE` boolean
  contract; `window-vm --server` returns the raw token in JSON instead of writing dumps.

## Repository layout

| Path | Role |
|---|---|
| `window-vm/` | Rust source — V8 host (`src/engine/`, `src/vm.rs`), chain, profiles, HTTP server |
| `window-vm/src/server.rs` | `--server` HTTP API (`GET /health`, `POST /solve`, `POST /solve-v3`) |
| `window/profiles/{mac,win,linux}.json` | cfsolve-v8-derived profiles (UA, UA-CH, screen, GPU, locale) |
| `window/answers/fingerprint.json` | Recorded probe surface |
| `window/assets/vm/` | Captured BotGuard VM programs (`script_7` is the working entry) |
| `window-vm/src/reload_template.bin` | Redacted v2 reload protobuf template (recovered from the Python reference) |
| `window-vm/src/v3.rs` | reCAPTCHA v3 pure-HTTP anchor → reload flow (PyPasser port, `api2` + `enterprise`) |
| `window-vm/src/v3_reload_template.bin` | Redacted standard v3 reload protobuf template; dynamic fields f1/f2/f8/f14 are patched per solve |
| `window-vm/src/v3_enterprise_reload_template.bin` | Redacted Enterprise v3 reload protobuf template; same dynamic fields |
| `Dockerfile`, `Dockerfile.profile` | Distroless nonroot per-profile server images (v3 pure-HTTP path) |
| `.github/workflows/{build,docker,release}.yml` | Cross-OS build artifacts, Docker images, tagged GitHub Release archives |
| `solve_service.py` | Audio/image shim + persistent ASR worker + standalone Python fallback |
| `scripts/wreq-integration.mjs` | End-to-end v2 verifier: `/solve` → redeem with `wreq-js` |
| `scripts/wreq-v3-integration.mjs` | End-to-end v3 verifier: `/solve-v3` → redeem with `wreq-js` |
| `.github/workflows/build.yml` | Cross-platform release builds (macOS x64/arm64, Windows x64, Linux x64) |
| `models/yolo_cls_best.pt` | Optional image-branch classifier |

## Build

Requirements: Rust stable, CMake, a C/C++ compiler, libclang, Git, and NASM on
Linux/Windows. V8 ships a prebuilt static library via `rusty_v8`; BoringSSL builds with
CMake. The first build takes several minutes.

```bash
cd window-vm
cargo build --release --bin window-vm
# macOS/Linux: window-vm/target/release/window-vm
# Windows:     window-vm\target\release\window-vm.exe
```

Prebuilt binaries for the other platforms are produced by the GitHub Actions workflow
(`.github/workflows/build.yml`); local cross-compilation is not required. Tagged releases
use `.github/workflows/release.yml` and upload archives for Linux x86_64/aarch64, macOS
x86_64/arm64 and Windows x86_64 (binary + runtime assets). Each archive is self-contained;
extract it and run `./window-vm --server` (or `solve-v3`) from the extracted directory.

### Docker

The v3 pure-HTTP server is also packaged as distroless nonroot images per profile:

```bash
docker build --build-arg PROFILE=mac -t recaptcha-v8:mac .
docker run --rm -p 8080:8080 recaptcha-v8:mac
docker run --rm -p 8080:8080 -e RC_CONCURRENCY=4 recaptcha-v8:mac
```

`PROFILE=mac|win|linux` copies only that cfsolve profile and sets `RC_PROFILE`. The base
stage (`docker build --target base -t recaptcha-v8-base:amd64 .`) contains only the binary;
`Dockerfile.profile` derives a per-profile image from it, exactly like cfsolve-v8. The
container listens on `0.0.0.0:8080` and serves `/health`, `/profiles`, `/solve-v3`;
`POST /solve` with `"version":"v3"` works too. Docker images target the v3 path and do not
bundle Python/Whisper for the v2 audio sidecar.

`.github/workflows/docker.yml` builds native `linux/amd64` and `linux/arm64` base + profile
images, pushes them to GitHub Container Registry (GHCR), and publishes multi-architecture
tags `:mac`, `:win`, `:linux` (plus per-arch tags `<profile>-amd64` / `<profile>-arm64`
and base tags) — so consumers pull an image, not a zip:

```bash
docker pull ghcr.io/<owner>/recaptcha-v8:win
docker run --rm -p 8080:8080 ghcr.io/<owner>/recaptcha-v8:win
```

The workflow also uploads gzipped image tarballs
(`recaptcha-v8-docker-<profile>-<arch>.tar.gz`) as fallback artifacts for
`docker load -i`. Packages pushed with `GITHUB_TOKEN` may default to private; make the
package public in the repository/org package settings if unauthenticated pulls are needed.

### Python sidecar

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python faster-whisper sherpa-onnx curl_cffi
export RC_PYTHON="$PWD/.venv/bin/python"
```

Parakeet auto-downloads once into `models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/`;
Whisper models download into the Hugging Face cache (or place
`models/faster-whisper-<name>/` next to `solve_service.py` to load locally):

| Model | Size | Notes |
|---|---|---|
| `parakeet-v2` | ~640 MB | **default primary** (English Parakeet TDT via `sherpa-onnx`, auto-downloaded once) |
| `small.en` | ~480 MB | default agreement/verification decoding (`beam_size=1`) |
| `distil-large-v3` | ~1.5 GB | optional Whisper primary (`--model distil-large-v3`), still checked by `small.en` |
| `base.en` | ~140 MB | fast Whisper-only option (`--model base.en`), less accurate |
| `tiny.en` | ~75 MB | smoke tests only |

Tuning knobs: `RC_PARAKEET_DIR` (local model directory), `RC_VERIFY_MODEL` (`none` disables
the second opinion), `RC_VERIFY_BEAM` (default `1`), `RC_MIN_LOGPROB` (Whisper primary gate,
default `-0.65`), `RC_VERIFY_SIMILARITY` (default `0.85`), `RC_CPU_THREADS`.

## CLI

```bash
RC_PYTHON="$PWD/.venv/bin/python" ./window-vm/target/release/window-vm solve \
  --url https://www.google.com/recaptcha/api2/demo \
  --sitekey 6Le-wvkSAAAAAPBMRTvw0Q4Muexq9bi0DJwx_mJ- \
  --profile win --model parakeet-v2 --rounds 8
```

- `--profile mac|win|linux` (aliases: `chrome-win`, `chrome-mac`, `chrome-linux`, `windows`,
  `macos`; default `win`).
- `--rounds` default `8`; low-confidence/failed transcriptions, userverify rejections and
  `doscaptcha` waits are bounded by the chain's guards.
- `--dump-dir <dir>` is optional; when set, a minted token is written to
  `token_<unix>.txt` + `tokens.log`, and media/reload dumps go there. Without it the CLI
  writes no files and prints the `RC_SOLVE` boolean contract.
- `--proxy http://user:pass@host:port` routes the whole session through a proxy.
- `--rounds 4`/`--model base.en` are faster but much less accurate on current noisy audio.

### reCAPTCHA v3 (pure HTTP)

```bash
./window-vm/target/release/window-vm solve-v3 \
  --url https://recaptcha-demo.appspot.com/recaptcha-v3-request-scores.php \
  --sitekey 6LdKlZEpAAAAAAOQjzC2v_d36tWxCl6dWsozdSy9 \
  --action examples/v3scores --profile win
```

Prints one JSON line (`ok`, `version`, `token`, `profile`, `elapsed_ms`, `render_version`,
`endpoint`, `action`, `anchor`, `reload`, `error`). `--action` is optional (default empty);
`--endpoint api2|enterprise` defaults to `api2`. Enterprise example:

```bash
./window-vm/target/release/window-vm solve-v3 \
  --url https://2captcha.com/demo/recaptcha-v3-enterprise \
  --sitekey 6Lel38UnAAAAAMRwKj9qLH2Ws4Tf2uTDQCyfgR6b \
  --action demo_action --endpoint enterprise --profile linux
```

The render version is fetched from `api.js` (`api2`) or `enterprise.js` (`enterprise`) per
endpoint+sitekey and cached in-process for one hour. The reload body is the selected
redacted template with fields `f1` (render version), `f2` (anchor token), `f8` (action) and
`f14` (sitekey) replaced on every call. `--profile mac|win|linux` uses the same
cfsolve-derived profile transport headers as v2, and `--proxy` is supported. No Python
sidecar or `RC_PYTHON` is needed for v3.

**v3 score note.** The Google standard demo verifier returned `score=0.9` on every tested
standard run across `mac`/`win`/`linux`. The 2captcha Enterprise demo verifier returns
`success:true` and `tokenProperties.valid:true`, but its informational `riskAnalysis.score`
is not deterministic on that demo — repeated real-Chrome `grecaptcha.enterprise.execute()`
calls in the same page returned scores from `0.1` to `0.9` too. Retrying up to 5 times with
fresh tokens improves the odds of a `> 0.7` score but cannot guarantee it; real production
sites must decide their own threshold and retry budget from their backend `siteverify`
response. The score check/retry loop lives in the wreq-js integration verifier because the
server only mints tokens and does not hold the site's secret key.

## HTTP server (`--server`)

```bash
RC_PYTHON="$PWD/.venv/bin/python" ./window-vm/target/release/window-vm --server \
  --listen 127.0.0.1:8080 --profile win
```

Flags/env (mirrors `cf-server`):

| Setting | Flag | Env | Default |
|---|---|---|---|
| listen address | `--listen` | `RC_LISTEN` / `CF_LISTEN` | `127.0.0.1:8080` |
| max concurrent solves | `--concurrency` | `RC_CONCURRENCY` / `CF_CONCURRENCY` | CPU count |
| max queued solves | `--queue` | `RC_QUEUE` / `CF_QUEUE` | `100` |
| default profile | `--profile` | `RC_PROFILE` / `CF_MACHINE` | random `mac`/`win`/`linux` per request |

Endpoints:

- `GET /health` → `{"ok":true,"solver":"recaptcha-v8","versions":["v2","v3"],"profiles":["mac","win","linux"],"concurrency":N,"queue_limit":100,"active":0,"queued":0}`
- `GET /profiles` → `{"ok":true,"profiles":["mac","win","linux"]}`
- `POST /solve` (v2 default) with JSON:

```json
{
  "url": "https://www.google.com/recaptcha/api2/demo",
  "sitekey": "6Le-wvkSAAAAAPBMRTvw0Q4Muexq9bi0DJwx_mJ-",
  "profile": "win",
  "model": "parakeet-v2",
  "rounds": 8,
  "timeout_ms": 600000
}
```

Optional fields: `proxy`, `mode` (`demo` or `link4m`), `alias`, `code`, `solve_image`,
`window` (`off` disables the VM probe hash). Successful response (HTTP 200):

```json
{
  "ok": true,
  "token": "03AFcWeA…",
  "profile": "win",
  "elapsed_ms": 24810,
  "anchor": "ok",
  "reload": "ok",
  "challenge": "acquired-audio",
  "solved": "transcribed",
  "error": null
}
```

Concurrency and queueing mirror the latest cfsolve-v8 `CF_QUEUE` update: every `/solve` and
`/solve-v3` request first takes a concurrency permit. If all `concurrency` workers are busy,
the request waits in a bounded queue of `queue_limit` requests; when that queue is full the
server immediately returns HTTP 429 `{"ok":false,"error":"solve queue limit reached"}`.
The server logs `queue=<limit>` at startup and `/health` reports live `active` / `queued`
counts. Waiter ordering is FIFO for the waiting set; a released permit wakes the next waiter.

Other failures return HTTP 500 with `{"ok":false,"token":null,"error":"…"}` (400 for bad
requests). **Server mode never writes dumps**:
`dump_dir` is unset, so only the JSON response carries the token. Each request gets its own
V8 isolate, cookie jar, wreq client and profile selection; the Whisper worker is shared and
loaded once per model.

### Async task API (recommended for v2)

V2 audio solves can take tens of seconds to several minutes (ASR re-rolls and 120 s
doscaptcha cooldowns), so clients should not keep one HTTP request open across that time.
Submit a task, get an id immediately, then poll it:

```bash
# Create a v2 task (same JSON body fields as POST /solve). Returns HTTP 202 immediately.
curl -sS -X POST http://127.0.0.1:8080/solve/tasks \
  -H 'content-type: application/json' \
  -d '{
    "url": "https://2captcha.com/demo/recaptcha-v2",
    "sitekey": "6LfD3PIbAAAAAJs_eEHvoOl75_83eXSqpPSRFJ_u",
    "profile": "win",
    "model": "parakeet-v2",
    "rounds": 8
  }'
# -> {"ok":true,"id":"<32-hex>","task_id":"<id>","version":"v2","status":"queued", ... ,"poll":"/tasks/<id>"}

# Poll until status is done (or failed). 202 response is returned by all create forms below.
curl -sS http://127.0.0.1:8080/tasks/<id>
```

Create aliases:

- `POST /solve/tasks` or `POST /tasks` — v2 task (body same as `/solve`)
- `POST /solve-v3/tasks` — v3 task (body same as `/solve-v3`)
- `POST /solve` or `POST /solve-v3` with `"async": true` in the JSON body — same task flow

Task states are `queued` → `running` → `done` or `failed`. A poll response includes
`ok`, `id`, `task_id`, `version`, `status`, `done`, `created_at_ms`, `started_at_ms`,
`finished_at_ms`, and `poll`. When finished, `result` is the same JSON object the sync
endpoint returns; a successful task also exposes the token at top level as `token`
(single-use, ~120 s lifetime), and a failed task exposes `error`. Polling returns HTTP 200
for `queued`/`running`/`done`, HTTP 200 with `ok:false`/`status:"failed"` for a failed
solve, and HTTP 404 `{"ok":false,"error":"task not found"}` for unknown ids. Completed
tasks are kept in memory (pruned after ~30 minutes when the store grows); restarting the
server clears task history.

Task creation goes through the same concurrency/queue gate (`--concurrency`, `--queue`):
a task that gets a worker permit or queue slot is accepted with 202; if all workers are
busy and the queue is full, creation returns HTTP 429 `solve queue limit reached` without
creating a task. The request that creates a task returns immediately even when the task is
still queued or running.

### v3 server endpoints

`POST /solve-v3` runs the pure-HTTP v3 path. `POST /solve` also accepts `"version":"v3"`
(and `recaptcha-v3` / `recaptcha_v3`), so existing v2 callers stay on the unchanged path:

```bash
curl -sS -X POST http://127.0.0.1:8080/solve-v3 \
  -H 'content-type: application/json' \
  -d '{
    "url": "https://recaptcha-demo.appspot.com/recaptcha-v3-request-scores.php",
    "sitekey": "6LdKlZEpAAAAAAOQjzC2v_d36tWxCl6dWsozdSy9",
    "action": "examples/v3scores",
    "endpoint": "api2",
    "profile": "win"
  }'
```

For Enterprise pass `"endpoint":"enterprise"`, the enterprise target URL/sitekey/action
from the CLI example above. Success returns HTTP 200 with `ok:true`, `version:"v3"`, the
`token`, `profile`, `elapsed_ms`, `render_version`, `endpoint`, `action`, `anchor:"ok"` and
`reload:"ok"`. v3 needs no `model`/`rounds` fields and no `RC_PYTHON` environment variable.

## Verify with wreq-js

`wreq-js@3.3.0` is installed by `bun install` (Bun-only JS toolchain). With the server running:

```bash
RC_SOLVER_URL=http://127.0.0.1:8080 \
  bun scripts/wreq-integration.mjs --profiles mac,win,linux --runs 10 \
  --model parakeet-v2 --rounds 8 --report integration-report.json
```

By default (`--target 2captcha`) the script solves the 2captcha reCAPTCHA v2 demo and
redeems each token in a fresh `wreq-js` session against its JSON verifier
(`https://2captcha.com/api/v1/captcha-demo/recaptcha/verify`). Pass `--target google` to
use the Google demo page/form instead (accepted means HTTP 200 with no
`recaptcha-error-message`). Each run is spaced by `--gap` milliseconds (default 5000) to
avoid audio rate limits. Tokens are single-use and expire in roughly 120 seconds, so
redemption happens right after minting. The script exits non-zero unless every run is
accepted; the report contains per-run status/elapsed timings but never stores tokens.

For v3, the dedicated verifier mints via `/solve-v3` and redeems each token with a fresh
`wreq-js` session (`chrome_149` + matching OS) against both supported reference variants:

```bash
RC_SOLVER_URL=http://127.0.0.1:8080 \
  bun scripts/wreq-v3-integration.mjs \
  --variants standard,enterprise --profiles mac,win,linux --runs 10 \
  --report integration-v3-report.json
```

- `standard` (`api2`): Google's official demo verifier — accepted requires `success:true`,
  expected hostname/action and `score >= 0.8` (override with `--min-score`).
- `enterprise`: 2captcha's Enterprise demo verifier — accepted requires `success:true`,
  `tokenProperties.valid:true` and hostname `2captcha.com`. A run passes only when the
  final `riskAnalysis.score` is strictly `> --enterprise-threshold` (default `0.7`).
  If the score is `<= 0.7`, the verifier retries that run up to
  `--enterprise-retries` times (default `5`, so at most 6 attempts total) with a fresh
  `/solve-v3` token each time; per-attempt scores and `attempts` are recorded in the
  report, and `ok` stays false if any run still ends at `<= 0.7`.

The Google demo backend's own `Over free quota` notice is reported separately — it appears
even when `success` is true. The script exits non-zero unless every token is accepted and
never stores tokens in the report.

## Offline self-test

```bash
cd window-vm
cargo test --release
./target/release/window-vm --selftest
```

`--selftest` validates the profile/answers surface, the 79-slot wire array, the hashOC
known-answer (`574824847`), lenient base64 byte counts for both captured `bc.txt` files,
the redacted v2 and v3 reload templates (the v3 check decodes the protobuf, patches
f1/f2/f8/f14 offline, and verifies static fields f16/f22 survive), and boots both VM
programs in V8 (`script_7` must emit a `!`-prefixed `bgdata` with zero host errors).

The Python reference remains usable directly for diagnostics and as a standalone fallback:

```bash
.venv/bin/python solve_service.py \
  --url https://www.google.com/recaptcha/api2/demo \
  --sitekey 6Le-wvkSAAAAAPBMRTvw0Q4Muexq9bi0DJwx_mJ- \
  --model parakeet-v2 --rounds 8 --window off
```
