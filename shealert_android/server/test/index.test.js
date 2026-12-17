import { test } from "node:test";
import assert from "node:assert/strict";
import { makeApp } from "../src/index.js";
import { AuthError } from "../src/auth.js";

function app(overrides = {}) {
  const calls = [];
  const handler = (name) => async (uid, body) => { calls.push({ name, uid, body }); return { status: 200, json: { ok: name } }; };
  const handlers = Object.fromEntries(["register", "code", "link", "unlink", "alert"].map((n) => [n, handler(n)]));
  const verify = async (t) => { if (t !== "good") throw new AuthError("bad"); return "uid-1"; };
  return { calls, fetch: makeApp({ verify, handlers: { ...handlers, ...overrides } }) };
}

const req = (path, { token = "good", body = "{}", method = "POST" } = {}) =>
  new Request(`https://x.workers.dev${path}`, { method, body: method === "GET" ? undefined : body, headers: token ? { authorization: `Bearer ${token}` } : {} });

test("missing_bearer_is_401", async () => {
  const r = await app().fetch(req("/v1/alert", { token: null }));
  assert.equal(r.status, 401);
  assert.deepEqual(await r.json(), { error: "unauthorized" });
});

test("bad_token_is_401", async () => {
  assert.equal((await app().fetch(req("/v1/alert", { token: "forged" }))).status, 401);
});

test("unknown_path_is_404", async () => {
  assert.equal((await app().fetch(req("/v1/nope"))).status, 404);
});

test("get_is_405", async () => {
  assert.equal((await app().fetch(req("/v1/alert", { method: "GET" }))).status, 405);
});

test("bad_json_is_400", async () => {
  const r = await app().fetch(req("/v1/alert", { body: "{not json" }));
  assert.equal(r.status, 400);
  assert.deepEqual(await r.json(), { error: "bad_request" });
});

test("routes_alert_to_handler", async () => {
  const a = app();
  const r = await a.fetch(req("/v1/alert", { body: JSON.stringify({ kind: "start" }) }));
  assert.equal(r.status, 200);
  assert.deepEqual(await r.json(), { ok: "alert" });
  assert.deepEqual(a.calls, [{ name: "alert", uid: "uid-1", body: { kind: "start" } }]);
});

test("handler_crash_is_500_without_details", async () => {
  const a = app({ alert: async () => { throw new Error("secret detail"); } });
  const r = await a.fetch(req("/v1/alert"));
  assert.equal(r.status, 500);
  assert.deepEqual(await r.json(), { error: "server_error" });
});
