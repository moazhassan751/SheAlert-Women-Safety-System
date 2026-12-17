// Cloudflare Worker entry: authenticate, route POST /v1/<action> to the handlers, and run the daily cleanup.
import { verifyIdToken, AuthError } from "./auth.js";
import { getAccessToken } from "./google.js";
import { Firestore } from "./firestore.js";
import { sendFcm } from "./fcm.js";
import { makeHandlers } from "./handlers.js";

const ACTIONS = new Set(["register", "code", "link", "unlink", "alert", "links"]);
const json = (status, obj) => new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json" } });

export function makeApp({ verify, handlers }) {
  return async (request) => {
    const action = new URL(request.url).pathname.match(/^\/v1\/([a-z]+)$/)?.[1];
    if (!action || !ACTIONS.has(action)) return json(404, { error: "not_found" });
    if (request.method !== "POST") return json(405, { error: "method_not_allowed" });
    const token = (request.headers.get("authorization") || "").match(/^Bearer (.+)$/)?.[1];
    let uid;
    try {
      if (!token) throw new AuthError("no token");
      uid = await verify(token);
    } catch (e) {
      if (e instanceof AuthError) return json(401, { error: "unauthorized" });
      return json(503, { error: "auth_unavailable" });
    }
    let body;
    try { body = JSON.parse((await request.text()) || "{}"); } catch { return json(400, { error: "bad_request" }); }
    try {
      const r = await handlers[action](uid, body);
      return json(r.status, r.json);
    } catch (e) {
      console.error(`${action} failed`, e?.message);
      return json(500, { error: "server_error" });
    }
  };
}

function build(env) {
  const sa = JSON.parse(env.SERVICE_ACCOUNT);
  const projectId = env.PROJECT_ID;
  const tokenFn = () => getAccessToken(sa);
  const handlers = makeHandlers({
    db: new Firestore(projectId, tokenFn),
    fcm: (fcmToken, data) => sendFcm(projectId, tokenFn, fetch, fcmToken, data),
    now: Date.now,
    random: (n) => crypto.getRandomValues(new Uint8Array(n)),
  });
  return { handlers, app: makeApp({ verify: (t) => verifyIdToken(t, projectId), handlers }) };
}

let built;
const get = (env) => (built ??= build(env));

export default {
  fetch: (request, env) => get(env).app(request),
  scheduled: (event, env, ctx) => ctx.waitUntil(get(env).handlers.cleanup()),
};
