import { test } from "node:test";
import assert from "node:assert/strict";
import { Firestore, encode, decode } from "../src/firestore.js";
import { fakeFetch } from "./helpers.js";

const BASE = "https://firestore.googleapis.com/v1/projects/p1/databases/(default)/documents";
const tokenFn = async () => "tok";

test("encode_decode_round_trip", () => {
  const obj = { s: "a", n: 3, d: 1.5, b: true, z: null };
  const f = encode(obj);
  assert.deepEqual(f, { s: { stringValue: "a" }, n: { integerValue: "3" }, d: { doubleValue: 1.5 }, b: { booleanValue: true }, z: { nullValue: null } });
  assert.deepEqual(decode(f), obj);
});

test("get_missing_returns_null", async () => {
  const fetch = fakeFetch(() => ({ status: 404, body: { error: { code: 404 } } }));
  assert.equal(await new Firestore("p1", tokenFn, fetch).get("devices/u1"), null);
  assert.equal(fetch.calls[0].url, `${BASE}/devices/u1`);
  assert.equal(fetch.calls[0].init.headers.authorization, "Bearer tok");
});

test("get_existing_decodes_fields", async () => {
  const fetch = fakeFetch(() => ({ body: { name: `${BASE}/devices/u1`, fields: { name: { stringValue: "Ayesha" } } } }));
  assert.deepEqual(await new Firestore("p1", tokenFn, fetch).get("devices/u1"), { name: "Ayesha" });
});

test("set_patches_whole_document", async () => {
  const fetch = fakeFetch(() => ({ body: {} }));
  await new Firestore("p1", tokenFn, fetch).set("codes/K7PQ2M", { uid: "u1", expiresAt: 5 });
  const c = fetch.calls[0];
  assert.equal(c.init.method, "PATCH");
  assert.equal(c.url, `${BASE}/codes/K7PQ2M`);
  assert.deepEqual(JSON.parse(c.init.body), { fields: { uid: { stringValue: "u1" }, expiresAt: { integerValue: "5" } } });
});

test("delete_sends_delete", async () => {
  const fetch = fakeFetch(() => ({ body: {} }));
  await new Firestore("p1", tokenFn, fetch).delete("links/a_b");
  assert.equal(fetch.calls[0].init.method, "DELETE");
});

test("where_runs_equality_query", async () => {
  const fetch = fakeFetch(() => ({ body: [
    { document: { name: `${BASE}/links/a_b`, fields: { sender: { stringValue: "a" }, receiver: { stringValue: "b" } } } },
    { readTime: "x" },
  ] }));
  const rows = await new Firestore("p1", tokenFn, fetch).where("links", "sender", "a");
  assert.deepEqual(rows, [{ id: "a_b", data: { sender: "a", receiver: "b" } }]);
  assert.equal(fetch.calls[0].url, `${BASE}:runQuery`);
  const q = JSON.parse(fetch.calls[0].init.body).structuredQuery;
  assert.deepEqual(q.from, [{ collectionId: "links" }]);
  assert.deepEqual(q.where.fieldFilter, { field: { fieldPath: "sender" }, op: "EQUAL", value: { stringValue: "a" } });
});

test("older_than_returns_ids", async () => {
  const fetch = fakeFetch(() => ({ body: [{ document: { name: `${BASE}/alerts/x1`, fields: {} } }] }));
  assert.deepEqual(await new Firestore("p1", tokenFn, fetch).olderThan("alerts", "createdAt", 100), ["x1"]);
  const f = JSON.parse(fetch.calls[0].init.body).structuredQuery.where.fieldFilter;
  assert.deepEqual(f, { field: { fieldPath: "createdAt" }, op: "LESS_THAN", value: { integerValue: "100" } });
});

test("server_error_throws", async () => {
  const fetch = fakeFetch(() => ({ status: 500, body: { error: { message: "boom" } } }));
  await assert.rejects(new Firestore("p1", tokenFn, fetch).get("devices/u1"));
});

test("calls_fetch_unbound_like_cloudflare_requires", async () => {
  // Cloudflare's fetch throws "Illegal invocation" when called as a method of another object.
  function strictFetch() {
    if (this !== undefined && this !== globalThis) throw new TypeError("Illegal invocation");
    return Promise.resolve(new Response(JSON.stringify({ fields: {} }), { status: 200 }));
  }
  assert.deepEqual(await new Firestore("p1", tokenFn, strictFetch).get("devices/u1"), {});
});

test("increment_commits_a_transform_and_returns_the_new_count", async () => {
  const fetch = fakeFetch(() => ({ body: { writeResults: [{ transformResults: [{ integerValue: "3" }] }] } }));
  const n = await new Firestore("p1", tokenFn, fetch).increment("rate/u1_alert_7", "count", { expiresAt: 5 });
  assert.equal(n, 3);
  assert.equal(fetch.calls[0].url, `${BASE}:commit`);
  assert.equal(fetch.calls[0].init.method, "POST");
  assert.deepEqual(JSON.parse(fetch.calls[0].init.body), { writes: [{
    update: { name: "projects/p1/databases/(default)/documents/rate/u1_alert_7", fields: { expiresAt: { integerValue: "5" } } },
    updateMask: { fieldPaths: ["expiresAt"] },
    updateTransforms: [{ fieldPath: "count", increment: { integerValue: "1" } }],
  }] });
});
