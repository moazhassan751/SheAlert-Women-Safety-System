// Smoke test for the deployed alerts server, using throw-away anonymous Firebase users.
//   node scripts/smoke.mjs <worker-url>                    full check with two scripted users (they are deleted after)
//   node scripts/smoke.mjs <worker-url> --link K7P-Q2M     act as a SENDER: link to the code shown in an app
//   node scripts/smoke.mjs <worker-url> --alert start|update|safe [sosId [sentAtMs]]   send an SOS (test) to the apps
//     linked by --link; sosId names one SOS (start..safe), sentAtMs lets you send a message "late" (default: now)
//   node scripts/smoke.mjs <worker-url> --code             act as a RECEIVER: print a code to type into an app
// The --link/--alert/--code user is kept in .smoke-user.json (git-ignored) so the steps can be run one by one.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const [url, flag, arg, sosId, sentAt] = process.argv.slice(2);
if (!url) { console.error("usage: node scripts/smoke.mjs <worker-url> [--link CODE | --alert KIND | --code]"); process.exit(2); }
const KEY = JSON.parse(readFileSync(here("../../app/google-services.json"), "utf8")).client[0].api_key[0].current_key;
const ID = "https://identitytoolkit.googleapis.com/v1/accounts";

async function post(u, body, headers = {}) {
  const r = await fetch(u, { method: "POST", headers: { "content-type": "application/json", ...headers }, body: JSON.stringify(body) });
  return { status: r.status, json: await r.json().catch(() => ({})) };
}
async function signUp() {
  const r = await post(`${ID}:signUp?key=${KEY}`, { returnSecureToken: true });
  if (r.status !== 200) throw new Error(`anonymous sign-up failed: ${JSON.stringify(r.json)}`);
  return { idToken: r.json.idToken, refreshToken: r.json.refreshToken, uid: r.json.localId };
}
async function refresh(user) {
  const r = await fetch(`https://securetoken.googleapis.com/v1/token?key=${KEY}`, {
    method: "POST", headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "refresh_token", refresh_token: user.refreshToken }),
  });
  const j = await r.json();
  return { ...user, idToken: j.id_token, refreshToken: j.refresh_token };
}
const call = (user, action, body = {}) => post(`${url.replace(/\/$/, "")}/v1/${action}`, body, user ? { authorization: `Bearer ${user.idToken}` } : {});
const show = (label, r) => console.log(`${label.padEnd(28)} ${r.status} ${JSON.stringify(r.json)}`);
const now = () => new Date().toTimeString().slice(0, 5);

async function savedUser() {
  const file = here("../.smoke-user.json");
  let u = existsSync(file) ? await refresh(JSON.parse(readFileSync(file, "utf8"))) : await signUp();
  writeFileSync(file, JSON.stringify(u));
  await call(u, "register", { fcmToken: "smoke-script", name: "Smoke test", phone: "" });
  return u;
}

if (flag === "--link") {
  const u = await savedUser();
  show("link (sender = script)", await call(u, "link", { code: arg }));
} else if (flag === "--alert") {
  const u = await savedUser();
  const body = { kind: arg || "start", reason: "a distress sound was detected", time: now(), test: true };
  if (sosId) Object.assign(body, { sosId, sentAt: Number(sentAt) || Date.now() });
  if (arg !== "safe") Object.assign(body, { lat: 24.8607 + Math.random() / 1000, lng: 67.0011, acc: 15 });
  show(`alert ${body.kind}`, await call(u, "alert", body));
} else if (flag === "--code") {
  const u = await savedUser();
  const r = await call(u, "code");
  show("code (receiver = script)", r);
  if (r.status === 200) console.log(`Type this code in the app: ${r.json.code.slice(0, 3)}-${r.json.code.slice(3)}`);
} else {
  const a = await signUp(), b = await signUp();
  const results = [];
  const step = async (label, p, expected) => { const r = await p; show(label, r); results.push(r.status === expected); return r; };
  await step("register A", call(a, "register", { fcmToken: "smoke-A", name: "Smoke A", phone: "" }), 200);
  await step("register B", call(b, "register", { fcmToken: "smoke-B", name: "Smoke B", phone: "" }), 200);
  const code = await step("code (B)", call(b, "code"), 200);
  await step("link (A -> B)", call(a, "link", { code: code.json.code }), 200);
  await step("link again, used code", call(a, "link", { code: code.json.code }), 404);
  await step("links (A sees B)", call(a, "links", {}), 200);
  await step("alert (A, test)", call(a, "alert", { kind: "start", reason: "smoke test", time: now(), test: true }), 200);
  await step("unlink", call(a, "unlink", { otherUid: b.uid }), 200);
  await step("no sign-in token", call(null, "alert", {}), 401);
  for (const u of [a, b]) await post(`${ID}:delete?key=${KEY}`, { idToken: u.idToken });
  const ok = results.every(Boolean);
  console.log(ok ? "SMOKE TEST PASSED" : "SMOKE TEST FAILED");
  process.exit(ok ? 0 : 1);
}
