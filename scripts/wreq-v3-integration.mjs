#!/usr/bin/env node
// End-to-end verifier for the reCAPTCHA v3 path (standard api2 + enterprise):
// POST /solve-v3 -> mint a token -> redeem it through a fresh wreq-js session against
// the variant's official/reference verifier. Tokens are never written to the report.
//
// Usage:
//   RC_SOLVER_URL=http://127.0.0.1:8080 bun scripts/wreq-v3-integration.mjs \
//     --variants standard,enterprise --profiles mac,win,linux --runs 10 \
//     --report integration-v3-report.json
import { writeFile } from "node:fs/promises";
import http from "node:http";
import https from "node:https";
import { createSession } from "wreq-js";

const VARIANTS = {
  standard: {
    endpoint: "api2",
    target: "https://recaptcha-demo.appspot.com/recaptcha-v3-request-scores.php",
    sitekey: "6LdKlZEpAAAAAAOQjzC2v_d36tWxCl6dWsozdSy9",
    action: "examples/v3scores",
    verifyUrl: "https://recaptcha-demo.appspot.com/recaptcha-v3-verify.php",
    expectedHost: "recaptcha-demo.appspot.com",
    kind: "google-siteverify",
  },
  enterprise: {
    endpoint: "enterprise",
    target: "https://2captcha.com/demo/recaptcha-v3-enterprise",
    sitekey: "6Lel38UnAAAAAMRwKj9qLH2Ws4Tf2uTDQCyfgR6b",
    action: "demo_action",
    verifyUrl: "https://2captcha.com/api/v1/captcha-demo/recaptcha-enterprise/verify",
    expectedHost: "2captcha.com",
    kind: "2captcha-enterprise",
  },
};
const OS_BY_PROFILE = {
  mac: "macos",
  win: "windows",
  linux: "linux",
  "chrome-mac": "macos",
  "chrome-win": "windows",
  "chrome-linux": "linux",
  macos: "macos",
  windows: "windows",
};

function args() {
  const out = {
    variants: "standard,enterprise",
    profiles: "mac,win,linux",
    runs: "10",
    "min-score": "0.8",
    "enterprise-threshold": "0.7",
    "enterprise-retries": "5",
    "gap-ms": "300",
    report: "",
  };
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, "");
    if (!(key in out)) throw new Error(`unknown flag ${argv[i]}`);
    out[key] = argv[++i];
  }
  return out;
}

const opts = args();
const solver = (process.env.RC_SOLVER_URL ?? "http://127.0.0.1:8080").replace(/\/+$/, "");
const variants = opts.variants
  .split(",")
  .map((s) => s.trim().toLowerCase())
  .filter(Boolean)
  .flatMap((v) => (v === "all" ? Object.keys(VARIANTS) : [v]));
for (const variant of variants) {
  if (!(variant in VARIANTS)) throw new Error(`unknown variant ${variant}`);
}
const profiles = opts.profiles.split(",").map((s) => s.trim()).filter(Boolean);
const runs = Number(opts.runs);
const minScore = Number(opts["min-score"]);
const enterpriseThreshold = Number(opts["enterprise-threshold"]);
const enterpriseRetries = Number(opts["enterprise-retries"]);
const gapMs = Number(opts["gap-ms"]);
if (!Number.isInteger(runs) || runs < 1) throw new Error("--runs must be a positive integer");
if (!Number.isInteger(enterpriseRetries) || enterpriseRetries < 0) {
  throw new Error("--enterprise-retries must be a non-negative integer");
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function postJson(url, payload) {
  return new Promise((resolve, reject) => {
    const target = new URL(url);
    const transport = target.protocol === "https:" ? https : http;
    const data = Buffer.from(JSON.stringify(payload));
    const req = transport.request(
      {
        hostname: target.hostname,
        port: target.port || (target.protocol === "https:" ? 443 : 80),
        path: target.pathname + target.search,
        method: "POST",
        headers: { "content-type": "application/json", "content-length": data.length },
      },
      (res) => {
        const chunks = [];
        res.on("data", (chunk) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let body;
          try {
            body = JSON.parse(text);
          } catch {
            return reject(new Error(`HTTP ${res.statusCode}: invalid JSON`));
          }
          resolve({ status: res.statusCode ?? 0, ok: (res.statusCode ?? 0) >= 200 && (res.statusCode ?? 0) < 300, body });
        });
      },
    );
    req.setTimeout(60_000, () => req.destroy(new Error("solver request timed out")));
    req.on("error", reject);
    req.end(data);
  });
}

async function solveV3(profile, variantName) {
  const variant = VARIANTS[variantName];
  const response = await postJson(`${solver}/solve-v3`, {
    url: variant.target,
    sitekey: variant.sitekey,
    action: variant.action,
    endpoint: variant.endpoint,
    profile,
  });
  const body = response.body;
  if (!response.ok || body.ok !== true || typeof body.token !== "string") {
    throw new Error(body.error ?? `solver HTTP ${response.status}`);
  }
  if (body.version !== "v3") throw new Error(`unexpected solver version ${body.version}`);
  if (body.endpoint !== variant.endpoint) throw new Error(`unexpected endpoint ${body.endpoint}`);
  if (body.token.length < 300) throw new Error(`short token (${body.token.length})`);
  return body;
}

async function redeem(profile, token, variantName) {
  const variant = VARIANTS[variantName];
  const os = OS_BY_PROFILE[profile];
  if (!os) throw new Error(`unsupported profile ${profile}`);
  const session = await createSession({ browser: "chrome_149", os });
  try {
    let response;
    if (variant.kind === "google-siteverify") {
      response = await session.fetch(variant.verifyUrl, {
        method: "POST",
        headers: { "content-type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({ action: variant.action, token }).toString(),
      });
    } else {
      response = await session.fetch(variant.verifyUrl, {
        method: "POST",
        headers: {
          accept: "*/*",
          "content-type": "application/json",
          origin: "https://2captcha.com",
          referer: "https://2captcha.com/demo",
        },
        body: JSON.stringify({ token, siteKey: variant.sitekey }),
      });
    }
    const text = await response.text();
    let body;
    try {
      body = JSON.parse(text);
    } catch {
      return { accepted: false, detail: `HTTP ${response.status}: non-JSON verifier response`, score: null };
    }

    if (variant.kind === "google-siteverify") {
      const score = typeof body.score === "number" ? body.score : null;
      const errorCodes = Array.isArray(body["error-codes"]) ? body["error-codes"] : [];
      const quotaOnly = errorCodes.every((e) => /Over free quota/i.test(e));
      const accepted =
        body.success === true &&
        body.hostname === variant.expectedHost &&
        body.action === variant.action &&
        score !== null &&
        score >= minScore;
      return {
        accepted,
        score,
        highScore: accepted,
        detail:
          `success=${body.success === true} score=${score ?? "null"} action=${JSON.stringify(body.action ?? null)}` +
          (quotaOnly ? " quota-notice=demo-only" : ""),
      };
    }

    const tokenProperties = body.tokenProperties ?? {};
    const riskAnalysis = body.riskAnalysis ?? {};
    const score = typeof riskAnalysis.score === "number" ? riskAnalysis.score : null;
    // 2captcha's enterprise verifier returns success/valid even when the informational
    // riskAnalysis.score is low; the run is only counted as passing when accepted and
    // the risk score is strictly greater than --enterprise-threshold (default 0.7).
    const accepted =
      body.success === true &&
      tokenProperties.valid === true &&
      tokenProperties.hostname === variant.expectedHost;
    const highScore = accepted && score !== null && score > enterpriseThreshold;
    return {
      accepted,
      score,
      highScore,
      detail: `success=${body.success === true} valid=${tokenProperties.valid === true} hostname=${tokenProperties.hostname ?? "null"} riskScore=${score ?? "null"}`,
    };
  } finally {
    await session.close();
  }
}

const report = {
  solver,
  version: "v3",
  minScore,
  enterpriseThreshold,
  enterpriseRetries,
  enterpriseMaxAttempts: 1 + enterpriseRetries,
  startedAt: new Date().toISOString(),
  variants: {},
};
let failed = false;

for (const variantName of variants) {
  const variant = VARIANTS[variantName];
  const variantReport = (report.variants[variantName] = {
    endpoint: variant.endpoint,
    target: variant.target,
    action: variant.action,
    verifyUrl: variant.verifyUrl,
    profiles: {},
  });
  for (const profile of profiles) {
    const rows = (variantReport.profiles[profile] = { passed: 0, accepted: 0, highScore: 0, runs: [] });
    for (let i = 1; i <= runs; i++) {
      const maxAttempts = variantName === "enterprise" ? 1 + enterpriseRetries : 1;
      const row = {
        run: i,
        solve: false,
        redeem: false,
        highScore: false,
        attempts: 0,
        scores: [],
        tokenLen: 0,
        elapsedMs: 0,
        score: null,
        error: null,
      };
      let lastError = null;
      for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        row.attempts = attempt;
        row.solve = false;
        row.redeem = false;
        row.highScore = false;
        row.tokenLen = 0;
        row.score = null;
        try {
          const outcome = await solveV3(profile, variantName);
          row.solve = true;
          row.tokenLen = outcome.token.length;
          row.elapsedMs += outcome.elapsed_ms ?? 0;
          row.renderVersion = outcome.render_version ?? null;
          const verified = await redeem(profile, outcome.token, variantName);
          row.redeem = verified.accepted;
          row.highScore = verified.highScore === true;
          row.score = verified.score;
          row.detail = verified.detail;
          row.scores.push(verified.score);
          if (variantName !== "enterprise" || (verified.accepted && verified.highScore)) {
            lastError = verified.accepted ? null : `verify rejected (${verified.detail})`;
            break;
          }
          lastError = verified.accepted
            ? `enterprise score ${verified.score} <= ${enterpriseThreshold}`
            : `verify rejected (${verified.detail})`;
        } catch (error) {
          row.scores.push(null);
          lastError = String(error.message ?? error);
        }
        if (attempt < maxAttempts) {
          console.log(
            `[${variantName} ${profile} ${i}/${runs}] retry ${attempt}/${enterpriseRetries}: ${lastError}`,
          );
          await sleep(Math.max(gapMs, 400));
        }
      }
      if (row.solve && row.redeem) rows.accepted += 1;
      if (row.solve && row.redeem && row.highScore) rows.passed += 1;
      else {
        failed = true;
        row.error = lastError ?? `score did not exceed ${enterpriseThreshold}`;
      }
      if (row.highScore) rows.highScore += 1;
      rows.runs.push(row);
      console.log(
        `[${variantName} ${profile} ${i}/${runs}] solve=${row.solve ? "ok" : "fail"} verify=${row.redeem ? "ok" : "fail"}` +
          ` score=${row.score ?? "n/a"} pass=${row.solve && row.redeem && row.highScore ? "yes" : "no"}` +
          ` attempts=${row.attempts} scores=${JSON.stringify(row.scores)} tokenLen=${row.tokenLen}` +
          ` elapsed=${row.elapsedMs}ms${row.error ? ` error=${row.error}` : ""}`,
      );
      if (gapMs > 0 && !(variantName === variants.at(-1) && profile === profiles.at(-1) && i === runs)) {
        await sleep(gapMs);
      }
    }
    if (variantName === "enterprise") {
      console.log(
        `[${variantName} ${profile}] ${rows.passed}/${runs} passed score>${enterpriseThreshold}` +
          ` (max ${1 + enterpriseRetries} attempts); accepted tokens ${rows.accepted}/${runs}`,
      );
    } else {
      console.log(
        `[${variantName} ${profile}] ${rows.passed}/${runs} accepted via wreq-js;` +
          ` score>=${minScore}: ${rows.highScore}/${runs}`,
      );
    }
  }
}

report.finishedAt = new Date().toISOString();
report.ok = !failed;
if (opts.report) await writeFile(opts.report, JSON.stringify(report, null, 2) + "\n");
const summary = {};
const accepted = {};
const highScore = {};
for (const [variantName, variant] of Object.entries(report.variants)) {
  summary[variantName] = Object.fromEntries(
    Object.entries(variant.profiles).map(([p, r]) => [p, `${r.passed}/${runs}`]),
  );
  accepted[variantName] = Object.fromEntries(
    Object.entries(variant.profiles).map(([p, r]) => [p, `${r.accepted}/${runs}`]),
  );
  highScore[variantName] = Object.fromEntries(
    Object.entries(variant.profiles).map(([p, r]) => [p, `${r.highScore}/${runs}`]),
  );
}
console.log(
  JSON.stringify({
    ok: report.ok,
    version: report.version,
    enterpriseThreshold: report.enterpriseThreshold,
    enterpriseMaxAttempts: report.enterpriseMaxAttempts,
    summary,
    accepted,
    highScore,
  }),
);
process.exit(report.ok ? 0 : 1);
