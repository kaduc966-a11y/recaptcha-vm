#!/usr/bin/env node
// End-to-end verifier: solves through the --server API, then redeems each token with a
// fresh wreq-js session against the Google reCAPTCHA v2 demo form. Tokens are single-use.
//
// Usage:
//   RC_SOLVER_URL=http://127.0.0.1:8080 bun scripts/wreq-integration.mjs \
//     --profiles mac,win,linux --runs 10 --model base.en
import { writeFile } from "node:fs/promises";
import http from "node:http";
import https from "node:https";
import { createSession } from "wreq-js";

const TARGETS = {
  "2captcha": {
    url: "https://2captcha.com/demo/recaptcha-v2",
    sitekey: "6LfD3PIbAAAAAJs_eEHvoOl75_83eXSqpPSRFJ_u",
    verifyUrl: "https://2captcha.com/api/v1/captcha-demo/recaptcha/verify",
    verifyMode: "json",
  },
  google: {
    url: "https://www.google.com/recaptcha/api2/demo",
    sitekey: "6Le-wvkSAAAAAPBMRTvw0Q4Muexq9bi0DJwx_mJ-",
    verifyUrl: "https://www.google.com/recaptcha/api2/demo",
    verifyMode: "form",
  },
};
const OS_BY_PROFILE = { mac: "macos", win: "windows", linux: "linux", "chrome-mac": "macos", "chrome-win": "windows", "chrome-linux": "linux" };

function args() {
  const out = { profiles: "mac,win,linux", runs: "10", model: "parakeet-v2", rounds: "8", target: "2captcha", gap: "5000", report: "" };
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
const profiles = opts.profiles.split(",").map((s) => s.trim()).filter(Boolean);
const runs = Number(opts.runs);
const target = TARGETS[opts.target];
if (!target) throw new Error(`unknown --target ${opts.target} (use 2captcha or google)`);
const gapMs = Number(opts.gap);
let nextProfile = false;

function postJson(url, payload) {
  // node:http with no client-side response timeout: a solve may legitimately wait through
  // a 120 s doscaptcha cooldown plus several low-confidence re-rolls.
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
    req.setTimeout(0);
    req.on("error", reject);
    req.end(data);
  });
}

async function solve(profile) {
  const response = await postJson(`${solver}/solve`, {
    url: target.url,
    sitekey: target.sitekey,
    profile,
    model: opts.model,
    rounds: Number(opts.rounds),
    timeout_ms: 600000,
  });
  const body = response.body;
  if (!response.ok || body.ok !== true || typeof body.token !== "string") {
    throw new Error(body.error ?? `HTTP ${response.status}`);
  }
  if (body.token.length < 300) throw new Error(`short token (${body.token.length})`);
  return body;
}

async function redeem(profile, token) {
  const os = OS_BY_PROFILE[profile] ?? "macos";
  const session = await createSession({ browser: "chrome_149", os });
  try {
    if (target.verifyMode === "json") {
      const response = await session.fetch(target.verifyUrl, {
        method: "POST",
        headers: {
          accept: "*/*",
          "content-type": "application/json",
          origin: "https://2captcha.com",
          referer: "https://2captcha.com/demo",
        },
        body: JSON.stringify({ answer: token, siteKey: target.sitekey }),
      });
      const text = await response.text();
      let body;
      try {
        body = JSON.parse(text);
      } catch {
        body = null;
      }
      return {
        accepted: response.status === 200 && body?.success === true,
        detail: `status=${response.status} success=${body?.success} body=${text.length}`,
      };
    }
    const form = new URLSearchParams({
      "g-recaptcha-response": token,
      input1: "Jane",
      input2: "Smith",
      input3: "stopallbots@gmail.com",
      radios: "option1",
    });
    const response = await session.fetch(target.verifyUrl, {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: form.toString(),
      redirect: "follow",
    });
    const html = await response.text();
    const rejected = /recaptcha-error-message|Please verify that you are not a robot/.test(html);
    return { accepted: response.status === 200 && !rejected, detail: `status=${response.status} body=${html.length}` };
  } finally {
    await session.close();
  }
}

const report = { solver, target: opts.target, startedAt: new Date().toISOString(), profiles: {} };
let failed = false;
for (const profile of profiles) {
  const rows = (report.profiles[profile] = { passed: 0, runs: [] });
  for (let i = 1; i <= runs; i++) {
    if (nextProfile && gapMs > 0) await new Promise((resolve) => setTimeout(resolve, gapMs));
    nextProfile = true;
    const row = { run: i, solve: false, redeem: false, tokenLen: 0, elapsedMs: 0, error: null };
    try {
      const outcome = await solve(profile);
      row.solve = true;
      row.tokenLen = outcome.token.length;
      const verified = await redeem(profile, outcome.token);
      row.redeem = verified.accepted;
      row.elapsedMs = outcome.elapsed_ms ?? 0;
      row.detail = verified.detail;
      if (!verified.accepted) row.error = `redeem rejected (${verified.detail})`;
    } catch (error) {
      row.error = String(error.message ?? error);
    }
    if (row.solve && row.redeem) rows.passed += 1;
    else failed = true;
    rows.runs.push(row);
    console.log(`[${profile} ${i}/${runs}] solve=${row.solve ? "ok" : "fail"} verify=${row.redeem ? "ok" : "fail"} tokenLen=${row.tokenLen} elapsed=${row.elapsedMs}ms${row.error ? ` error=${row.error}` : ""}`);
  }
  console.log(`[${profile}] ${rows.passed}/${runs} accepted via wreq-js`);
}
report.finishedAt = new Date().toISOString();
report.ok = !failed;
if (opts.report) await writeFile(opts.report, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify({ ok: report.ok, summary: Object.fromEntries(Object.entries(report.profiles).map(([p, r]) => [p, `${r.passed}/${runs}`])) }));
process.exit(report.ok ? 0 : 1);
