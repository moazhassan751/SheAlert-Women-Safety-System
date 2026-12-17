import { test } from "node:test";
import assert from "node:assert/strict";
import { verifyIdToken, AuthError } from "../src/auth.js";
import { makeSigner, fakeFetch } from "./helpers.js";

const PROJECT = "shealert-ebcb5";
const NOW = 1_800_000_000_000; // ms
const sec = Math.floor(NOW / 1000);
const good = { aud: PROJECT, iss: `https://securetoken.google.com/${PROJECT}`, sub: "uid-123", iat: sec - 10, exp: sec + 3000 };

async function setup() {
  const s = await makeSigner("kid-1");
  const fetch = fakeFetch(() => ({ body: { keys: [s.jwk] }, headers: { "content-type": "application/json", "cache-control": "public, max-age=3600" } }));
  return { s, opts: { fetch, now: () => NOW, cache: {} } };
}

test("accepts_valid_token", async () => {
  const { s, opts } = await setup();
  assert.equal(await verifyIdToken(await s.sign(good), PROJECT, opts), "uid-123");
});

test("caches_keys_between_calls", async () => {
  const { s, opts } = await setup();
  await verifyIdToken(await s.sign(good), PROJECT, opts);
  await verifyIdToken(await s.sign(good), PROJECT, opts);
  assert.equal(opts.fetch.calls.length, 1);
});

for (const [name, payload] of [
  ["rejects_expired", { ...good, exp: sec - 1 }],
  ["rejects_wrong_audience", { ...good, aud: "other-project" }],
  ["rejects_wrong_issuer", { ...good, iss: "https://securetoken.google.com/other" }],
  ["rejects_empty_subject", { ...good, sub: "" }],
  ["rejects_issued_in_future", { ...good, iat: sec + 600 }],
]) {
  test(name, async () => {
    const { s, opts } = await setup();
    await assert.rejects(verifyIdToken(await s.sign(payload), PROJECT, opts), AuthError);
  });
}

test("rejects_unknown_kid", async () => {
  const { opts } = await setup();
  const other = await makeSigner("kid-2");
  await assert.rejects(verifyIdToken(await other.sign(good), PROJECT, opts), AuthError);
});

test("rejects_bad_signature", async () => {
  const { opts } = await setup();
  const forger = await makeSigner("kid-1"); // same kid, different key
  await assert.rejects(verifyIdToken(await forger.sign(good), PROJECT, opts), AuthError);
});

test("rejects_garbage", async () => {
  const { opts } = await setup();
  await assert.rejects(verifyIdToken("not.a.jwt", PROJECT, opts), AuthError);
  await assert.rejects(verifyIdToken("", PROJECT, opts), AuthError);
});

test("rejects_non_rs256", async () => {
  const { s, opts } = await setup();
  await assert.rejects(verifyIdToken(await s.sign(good, { alg: "HS256" }), PROJECT, opts), AuthError);
});

test("key_server_down_is_not_an_auth_error", async () => {
  const { s } = await setup();
  const fetch = fakeFetch(() => ({ status: 503, body: {} }));
  await assert.rejects(verifyIdToken(await s.sign(good), PROJECT, { fetch, now: () => NOW, cache: {} }), (e) => !(e instanceof AuthError));
});
