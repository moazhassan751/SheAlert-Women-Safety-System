import { test } from "node:test";
import assert from "node:assert/strict";
import { makeHandlers } from "../src/handlers.js";
import { fakeDb, fakeFcm, clock, random } from "./fakes.js";

function setup(fcmResults) {
  const db = fakeDb(), fcm = fakeFcm(fcmResults), c = clock();
  const h = makeHandlers({ db, fcm, now: c.now, random });
  h._db = db; h._now = c.now;
  return { db, fcm, c, h };
}

async function registered(h, uid, name, phone = "") {
  await h.register(uid, { fcmToken: `tok-${uid}`, name, phone });
}

async function linked(h, sender, receiver) {
  const { json } = await h.code(receiver, {});
  return h.link(sender, { code: json.code });
}

test("register_stores_device", async () => {
  const { db, h, c } = setup();
  const r = await h.register("u1", { fcmToken: "t1", name: "Ayesha", phone: "+923001234567" });
  assert.deepEqual(r, { status: 200, json: { ok: true } });
  assert.deepEqual(db.docs.get("devices/u1"), { fcmToken: "t1", name: "Ayesha", phone: "+923001234567", updatedAt: c.now() });
});

test("register_requires_token", async () => {
  const { h } = setup();
  assert.equal((await h.register("u1", { name: "x" })).status, 400);
});

test("code_has_6_chars_from_alphabet_and_15_min_expiry", async () => {
  const { db, h, c } = setup();
  await registered(h, "r1", "Sara");
  const { status, json } = await h.code("r1", {});
  assert.equal(status, 200);
  assert.match(json.code, /^[23456789ABCDEFGHJKMNPQRSTUVWXYZ]{6}$/);
  assert.equal(json.expiresAt, c.now() + 15 * 60_000);
  assert.deepEqual(db.docs.get(`codes/${json.code}`), { uid: "r1", name: "Sara", expiresAt: json.expiresAt });
});

test("link_creates_link_and_notifies_receiver", async () => {
  const { db, fcm, h } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara");
  const { json: code } = await h.code("r1", {});
  const r = await h.link("s1", { code: `${code.code.slice(0, 3)}-${code.code.slice(3)}`.toLowerCase() });
  assert.deepEqual(r, { status: 200, json: { receiverUid: "r1", receiverName: "Sara" } });
  const l = db.docs.get("links/s1_r1");
  assert.equal(l.sender, "s1"); assert.equal(l.receiver, "r1"); assert.equal(l.senderName, "Ayesha"); assert.equal(l.receiverName, "Sara");
  assert.deepEqual(fcm.sent, [{ token: "tok-r1", data: { type: "linked", senderUid: "s1", senderName: "Ayesha" } }]);
});

test("link_rejects_unknown_code", async () => {
  const { h, db } = setup();
  assert.deepEqual(await h.link("s1", { code: "K7PQ2M" }), { status: 404, json: { error: "code_not_found" } });
  assert.deepEqual(await h.link("s1", { code: "nonsense!" }), { status: 404, json: { error: "code_not_found" } });
  assert.equal(db.paths("links/").length, 0);
});

test("link_rejects_expired_code", async () => {
  const { h, db, c } = setup();
  await registered(h, "r1", "Sara");
  const { json } = await h.code("r1", {});
  c.advance(15 * 60_000 + 1);
  assert.deepEqual(await h.link("s1", { code: json.code }), { status: 410, json: { error: "code_expired" } });
  assert.equal(db.paths("links/").length, 0);
});

test("code_is_single_use", async () => {
  const { h } = setup();
  await registered(h, "r1", "Sara");
  const { json } = await h.code("r1", {});
  assert.equal((await h.link("s1", { code: json.code })).status, 200);
  assert.deepEqual(await h.link("s2", { code: json.code }), { status: 404, json: { error: "code_not_found" } });
});

test("link_is_idempotent", async () => {
  const { h, db } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara");
  await linked(h, "s1", "r1"); await linked(h, "s1", "r1");
  assert.deepEqual(db.paths("links/"), ["links/s1_r1"]);
});

test("link_rejects_self", async () => {
  const { h, db } = setup();
  await registered(h, "s1", "Ayesha");
  const { json } = await h.code("s1", {});
  assert.deepEqual(await h.link("s1", { code: json.code }), { status: 400, json: { error: "self_link" } });
  assert.equal(db.paths("links/").length, 0);
});

test("unlink_removes_both_directions", async () => {
  const { h, db } = setup();
  await linked(h, "s1", "r1"); await linked(h, "r1", "s1");
  assert.equal(db.paths("links/").length, 2);
  assert.deepEqual(await h.unlink("r1", { otherUid: "s1" }), { status: 200, json: { ok: true } });
  assert.equal(db.paths("links/").length, 0);
});

const alertBody = { kind: "start", reason: "a distress sound was detected", time: "19:42", lat: 24.86, lng: 67.01, acc: 12, test: true,
  sosId: "ep-7f3a", sentAt: 1_800_000_000_123 };

test("alert_sends_to_every_linked_receiver", async () => {
  const { h, fcm, db } = setup();
  await registered(h, "s1", "Ayesha", "+923001234567"); await registered(h, "r1", "Sara"); await registered(h, "r2", "Hina");
  await linked(h, "s1", "r1"); await linked(h, "s1", "r2");
  fcm.sent.length = 0;
  assert.deepEqual(await h.alert("s1", alertBody), { status: 200, json: { sent: 2, total: 2 } });
  assert.deepEqual(fcm.sent.map((m) => m.token).sort(), ["tok-r1", "tok-r2"]);
  assert.deepEqual(fcm.sent[0].data, {
    type: "sos", kind: "start", senderUid: "s1", senderName: "Ayesha", senderPhone: "+923001234567",
    reason: "a distress sound was detected", time: "19:42", lat: "24.86", lng: "67.01", acc: "12", test: "1",
    sosId: "ep-7f3a", sentAt: "1800000000123",
  });
  assert.equal(db.paths("alerts/").length, 1);
});

test("alert_without_location_sends_empty_strings", async () => {
  const { h, fcm } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara"); await linked(h, "s1", "r1");
  fcm.sent.length = 0;
  await h.alert("s1", { kind: "safe", reason: "", time: "19:58", test: false });
  assert.equal(fcm.sent[0].data.lat, ""); assert.equal(fcm.sent[0].data.test, "0"); assert.equal(fcm.sent[0].data.kind, "safe");
  assert.equal(fcm.sent[0].data.sosId, ""); assert.equal(fcm.sent[0].data.sentAt, "");
});

test("alert_drops_oversized_or_non_string_sosId", async () => {
  const { h, fcm } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara"); await linked(h, "s1", "r1");
  fcm.sent.length = 0;
  await h.alert("s1", { ...alertBody, sosId: "x".repeat(65) });
  await h.alert("s1", { ...alertBody, sosId: 42, sentAt: "soon" });
  assert.deepEqual(fcm.sent.map((m) => [m.data.sosId, m.data.sentAt]), [["", "1800000000123"], ["", ""]]);
});

test("alert_counts_unregistered_tokens_as_not_sent", async () => {
  const { h, db } = setup({ "tok-r2": "unregistered" });
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara"); await registered(h, "r2", "Hina");
  await linked(h, "s1", "r1"); await linked(h, "s1", "r2");
  assert.deepEqual((await h.alert("s1", alertBody)).json, { sent: 1, total: 2 });
  assert.equal(db.docs.get("devices/r2").fcmToken, "");
  assert.equal(db.docs.get("devices/r1").fcmToken, "tok-r1");
});

test("alert_with_no_links_returns_zero", async () => {
  const { h } = setup();
  await registered(h, "s1", "Ayesha");
  assert.deepEqual(await h.alert("s1", alertBody), { status: 200, json: { sent: 0, total: 0 } });
});

test("alert_rate_limited_after_10_per_minute", async () => {
  const { h, c } = setup();
  await registered(h, "s1", "Ayesha");
  for (let i = 0; i < 10; i++) assert.equal((await h.alert("s1", alertBody)).status, 200);
  assert.deepEqual(await h.alert("s1", alertBody), { status: 429, json: { error: "rate_limited" } });
  c.advance(60_000);
  assert.equal((await h.alert("s1", alertBody)).status, 200);
});

test("link_attempts_limited_to_10_per_15_min", async () => {
  const { h, c } = setup();
  await registered(h, "s1", "Ayesha");
  for (let i = 0; i < 10; i++) assert.equal((await h.link("s1", { code: "ABCDEF" })).status, 404);
  assert.deepEqual(await h.link("s1", { code: "ABCDEF" }), { status: 429, json: { error: "rate_limited" } });
  c.advance(15 * 60_000);
  assert.equal((await h.link("s1", { code: "ABCDEF" })).status, 404);
});

test("codes_limited_to_10_per_15_min", async () => {
  const { h, c } = setup();
  await registered(h, "r1", "Sara");
  for (let i = 0; i < 10; i++) assert.equal((await h.code("r1", {})).status, 200);
  assert.deepEqual(await h.code("r1", {}), { status: 429, json: { error: "rate_limited" } });
  c.advance(15 * 60_000);
  assert.equal((await h.code("r1", {})).status, 200);
});

test("register_limited_to_20_per_hour", async () => {
  const { h, c } = setup();
  for (let i = 0; i < 20; i++) assert.equal((await h.register("u1", { fcmToken: `t${i}` })).status, 200);
  assert.deepEqual(await h.register("u1", { fcmToken: "t20" }), { status: 429, json: { error: "rate_limited" } });
  c.advance(3600_000);
  assert.equal((await h.register("u1", { fcmToken: "t21" })).status, 200);
});

test("limits_are_separate_per_action", async () => {
  const { h } = setup();
  await registered(h, "s1", "Ayesha");
  for (let i = 0; i < 10; i++) await h.link("s1", { code: "ABCDEF" });
  assert.equal((await h.alert("s1", alertBody)).status, 200);
  assert.equal((await h.code("s1", {})).status, 200);
});

test("rate_limit_holds_for_simultaneous_alerts", async () => {
  const { h } = setup();
  await registered(h, "s1", "Ayesha");
  const results = await Promise.all(Array.from({ length: 15 }, () => h.alert("s1", alertBody)));
  assert.equal(results.filter((r) => r.status === 200).length, 10);
});

test("cleanup_deletes_expired_rate_counters", async () => {
  const { h, db, c } = setup();
  await registered(h, "s1", "Ayesha");
  await h.alert("s1", alertBody);
  assert.ok(db.paths("rate/").length > 0);
  c.advance(2 * 3600_000);
  await h.cleanup();
  assert.deepEqual(db.paths("rate/"), []);
});

test("alert_keeps_going_when_one_receiver_fails", async () => {
  const { h, fcm } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara"); await registered(h, "r2", "Hina");
  await linked(h, "s1", "r1"); await linked(h, "s1", "r2");
  const real = fcm;
  const flaky = async (token, data) => { if (token === "tok-r1") throw new Error("network"); return real(token, data); };
  const h2 = makeHandlers({ db: h._db, fcm: flaky, now: h._now, random });
  assert.deepEqual((await h2.alert("s1", alertBody)).json, { sent: 1, total: 2 });
});

test("links_lists_who_i_alert_and_who_alerts_me", async () => {
  const { h } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara"); await registered(h, "s2", "Hina");
  await linked(h, "s1", "r1"); await linked(h, "s2", "s1");
  assert.deepEqual(await h.links("s1", {}), { status: 200, json: {
    sending: [{ uid: "r1", name: "Sara" }], receiving: [{ uid: "s2", name: "Hina" }],
  } });
});

test("alert_rejects_unknown_kind", async () => {
  const { h } = setup();
  assert.deepEqual(await h.alert("s1", { ...alertBody, kind: "party" }), { status: 400, json: { error: "bad_request" } });
  assert.equal((await h.alert("s1", { kind: "start" })).status, 400);
});

test("cleanup_deletes_old_alerts_and_expired_codes", async () => {
  const { h, db, c } = setup();
  await registered(h, "s1", "Ayesha"); await registered(h, "r1", "Sara");
  await h.alert("s1", alertBody);
  const { json } = await h.code("r1", {});
  c.advance(8 * 24 * 3600_000);
  await h.alert("s1", alertBody); // a fresh one, kept
  const fresh = await h.code("r1", {});
  await h.cleanup();
  assert.equal(db.paths("alerts/").length, 1);
  assert.deepEqual(db.paths("codes/"), [`codes/${fresh.json.code}`]);
  assert.ok(!db.docs.has(`codes/${json.code}`));
});
