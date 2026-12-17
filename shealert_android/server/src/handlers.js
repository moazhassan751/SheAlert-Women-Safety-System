// The server's rules, independent of HTTP, Firestore and FCM (all injected, so they can be tested in memory).
import { newCode, normalizeCode } from "./codes.js";

const CODE_TTL_MS = 15 * 60_000;
const RATE_WINDOW_MS = 60_000;
const RATE_MAX = 10;
const KEEP_ALERTS_MS = 7 * 24 * 3600_000;
const KINDS = new Set(["start", "update", "safe"]);

const ok = (json) => ({ status: 200, json });
const fail = (status, error) => ({ status, json: { error } });
const str = (v) => (typeof v === "string" ? v : "");
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? String(v) : "");
const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

export function makeHandlers({ db, fcm, now, random }) {
  const device = async (uid) => (await db.get(`devices/${uid}`)) || {};

  async function register(uid, body) {
    if (!body || typeof body.fcmToken !== "string" || !body.fcmToken) return fail(400, "bad_request");
    await db.set(`devices/${uid}`, { fcmToken: body.fcmToken, name: str(body.name), phone: str(body.phone), updatedAt: now() });
    return ok({ ok: true });
  }

  async function code(uid) {
    const c = newCode(random(6));
    const expiresAt = now() + CODE_TTL_MS;
    await db.set(`codes/${c}`, { uid, name: str((await device(uid)).name), expiresAt });
    return ok({ code: c, expiresAt });
  }

  async function link(uid, body) {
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

  async function allowed(uid) {
    const r = await db.get(`rate/${uid}`);
    if (r && now() - r.windowStart < RATE_WINDOW_MS) {
      if (r.count >= RATE_MAX) return false;
      await db.set(`rate/${uid}`, { windowStart: r.windowStart, count: r.count + 1 });
    } else {
      await db.set(`rate/${uid}`, { windowStart: now(), count: 1 });
    }
    return true;
  }

  async function alert(uid, body) {
    if (!body || !KINDS.has(body.kind) || typeof body.reason !== "string" || typeof body.time !== "string" || !body.time)
      return fail(400, "bad_request");
    if (!(await allowed(uid))) return fail(429, "rate_limited");
    const me = await device(uid);
    const data = {
      type: "sos", kind: body.kind, senderUid: uid, senderName: str(me.name), senderPhone: str(me.phone),
      reason: body.reason, time: body.time, lat: num(body.lat), lng: num(body.lng), acc: num(body.acc), test: body.test ? "1" : "0",
    };
    const links = await db.where("links", "sender", uid);
    let sent = 0;
    for (const { data: l } of links) {
      const d = await db.get(`devices/${l.receiver}`);
      if (!d?.fcmToken) continue;
      const res = await fcm(d.fcmToken, data);
      if (res === "ok") sent++;
      else if (res === "unregistered") await db.set(`devices/${l.receiver}`, { ...d, fcmToken: "" });
    }
    await db.set(`alerts/${now()}-${hex(random(4))}`, { sender: uid, kind: body.kind, test: Boolean(body.test), createdAt: now(), sent, total: links.length });
    return ok({ sent, total: links.length });
  }

  async function cleanup() {
    for (const id of await db.olderThan("alerts", "createdAt", now() - KEEP_ALERTS_MS)) await db.delete(`alerts/${id}`);
    for (const id of await db.olderThan("codes", "expiresAt", now())) await db.delete(`codes/${id}`);
  }

  return { register, code, link, unlink, alert, cleanup };
}
