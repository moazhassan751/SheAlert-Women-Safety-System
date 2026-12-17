// The server's rules, independent of HTTP, Firestore and FCM (all injected, so they can be tested in memory).
import { newCode, normalizeCode } from "./codes.js";

const CODE_TTL_MS = 15 * 60_000;
// Per-account limits: [max calls, window]. Alerts stay generous; the rest stop quota drain and code guessing.
const LIMITS = {
  alert: [10, 60_000],
  link: [10, 15 * 60_000],
  code: [10, 15 * 60_000],
  register: [20, 3600_000],
};
const KEEP_ALERTS_MS = 7 * 24 * 3600_000;
const KINDS = new Set(["start", "update", "safe"]);

const ok = (json) => ({ status: 200, json });
const fail = (status, error) => ({ status, json: { error } });
const str = (v) => (typeof v === "string" ? v : "");
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? String(v) : "");
const sosId = (v) => (typeof v === "string" && v.length <= 64 ? v : "");
const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

export function makeHandlers({ db, fcm, now, random }) {
  const device = async (uid) => (await db.get(`devices/${uid}`)) || {};

  async function register(uid, body) {
    if (!body || typeof body.fcmToken !== "string" || !body.fcmToken) return fail(400, "bad_request");
    if (!(await allowed(uid, "register"))) return fail(429, "rate_limited");
    await db.set(`devices/${uid}`, { fcmToken: body.fcmToken, name: str(body.name), phone: str(body.phone), updatedAt: now() });
    return ok({ ok: true });
  }

  async function code(uid) {
    if (!(await allowed(uid, "code"))) return fail(429, "rate_limited");
    const c = newCode(random(6));
    const expiresAt = now() + CODE_TTL_MS;
    await db.set(`codes/${c}`, { uid, name: str((await device(uid)).name), expiresAt });
    return ok({ code: c, expiresAt });
  }

  async function link(uid, body) {
    if (!(await allowed(uid, "link"))) return fail(429, "rate_limited");
    const c = normalizeCode(body?.code);
    const entry = c && (await db.get(`codes/${c}`));
    if (!entry) return fail(404, "code_not_found");
    if (entry.expiresAt <= now()) { await db.delete(`codes/${c}`); return fail(410, "code_expired"); }
    if (entry.uid === uid) return fail(400, "self_link");
    const senderName = str((await device(uid)).name);
    await db.set(`links/${uid}_${entry.uid}`, { sender: uid, receiver: entry.uid, senderName, receiverName: entry.name, createdAt: now() });
    await db.delete(`codes/${c}`);
    const token = (await device(entry.uid)).fcmToken;
    if (token) await fcm(token, { type: "linked", senderUid: uid, senderName });
    return ok({ receiverUid: entry.uid, receiverName: entry.name });
  }

  async function unlink(uid, body) {
    if (typeof body?.otherUid !== "string" || !body.otherUid) return fail(400, "bad_request");
    await db.delete(`links/${uid}_${body.otherUid}`);
    await db.delete(`links/${body.otherUid}_${uid}`);
    return ok({ ok: true });
  }

  // One counter per action and time window, added to in a single server-side step, so calls that arrive
  // together cannot slip past the limit. Expired counters are removed by cleanup().
  async function allowed(uid, action) {
    const [max, windowMs] = LIMITS[action];
    const bucket = Math.floor(now() / windowMs);
    const n = await db.increment(`rate/${uid}_${action}_${bucket}`, "count", { expiresAt: (bucket + 1) * windowMs });
    return n <= max;
  }

  async function links(uid) {
    const pick = (field, name) => (l) => ({ uid: l.data[field], name: str(l.data[name]) });
    return ok({
      sending: (await db.where("links", "sender", uid)).map(pick("receiver", "receiverName")),
      receiving: (await db.where("links", "receiver", uid)).map(pick("sender", "senderName")),
    });
  }

  async function alert(uid, body) {
    if (!body || !KINDS.has(body.kind) || typeof body.reason !== "string" || typeof body.time !== "string" || !body.time)
      return fail(400, "bad_request");
    if (!(await allowed(uid, "alert"))) return fail(429, "rate_limited");
    const me = await device(uid);
    const data = {
      type: "sos", kind: body.kind, senderUid: uid, senderName: str(me.name), senderPhone: str(me.phone),
      reason: body.reason, time: body.time, lat: num(body.lat), lng: num(body.lng), acc: num(body.acc), test: body.test ? "1" : "0",
      sosId: sosId(body.sosId), sentAt: num(body.sentAt),   // the receiving app uses these to order messages
    };
    const links = await db.where("links", "sender", uid);
    let sent = 0;
    for (const { data: l } of links) {
      const d = await db.get(`devices/${l.receiver}`);
      if (!d?.fcmToken) continue;
      const res = await fcm(d.fcmToken, data).catch(() => "error"); // one failure must not stop the others
      if (res === "ok") sent++;
      else if (res === "unregistered") await db.set(`devices/${l.receiver}`, { ...d, fcmToken: "" });
    }
    await db.set(`alerts/${now()}-${hex(random(4))}`, { sender: uid, kind: body.kind, test: Boolean(body.test), createdAt: now(), sent, total: links.length });
    return ok({ sent, total: links.length });
  }

  async function cleanup() {
    for (const id of await db.olderThan("alerts", "createdAt", now() - KEEP_ALERTS_MS)) await db.delete(`alerts/${id}`);
    for (const id of await db.olderThan("codes", "expiresAt", now())) await db.delete(`codes/${id}`);
    for (const id of await db.olderThan("rate", "expiresAt", now())) await db.delete(`rate/${id}`);
  }

  return { register, code, link, unlink, alert, links, cleanup };
}
