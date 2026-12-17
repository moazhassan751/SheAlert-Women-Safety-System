import { test } from "node:test";
import assert from "node:assert/strict";
import { sendFcm } from "../src/fcm.js";
import { fakeFetch } from "./helpers.js";

const tokenFn = async () => "tok";

test("sends_high_priority_data", async () => {
  const fetch = fakeFetch(() => ({ body: { name: "projects/p1/messages/1" } }));
  assert.equal(await sendFcm("p1", tokenFn, fetch, "dev-token", { type: "sos", kind: "start" }), "ok");
  const c = fetch.calls[0];
  assert.equal(c.url, "https://fcm.googleapis.com/v1/projects/p1/messages:send");
  assert.equal(c.init.headers.authorization, "Bearer tok");
  assert.deepEqual(JSON.parse(c.init.body), {
    message: { token: "dev-token", data: { type: "sos", kind: "start" }, android: { priority: "HIGH", ttl: "3600s" } },
  });
});

test("maps_404_UNREGISTERED_to_unregistered", async () => {
  const fetch = fakeFetch(() => ({ status: 404, body: { error: { status: "NOT_FOUND", details: [{ "@type": "type.googleapis.com/google.firebase.fcm.v1.FcmError", errorCode: "UNREGISTERED" }] } } }));
  assert.equal(await sendFcm("p1", tokenFn, fetch, "old", { type: "sos" }), "unregistered");
});

test("maps_500_to_error", async () => {
  const fetch = fakeFetch(() => ({ status: 500, body: { error: { status: "INTERNAL" } } }));
  assert.equal(await sendFcm("p1", tokenFn, fetch, "t", { type: "sos" }), "error");
});

test("network_failure_is_error", async () => {
  const fetch = async () => { throw new Error("offline"); };
  assert.equal(await sendFcm("p1", tokenFn, fetch, "t", { type: "sos" }), "error");
});
