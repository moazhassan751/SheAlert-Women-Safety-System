// Verifies a Firebase Authentication ID token (RS256 JWT) and returns the user's uid.
import { RS256, b64urlDecode, parsePart, utf8 } from "./jwt.js";

export class AuthError extends Error {}

const JWKS_URL = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com";
const moduleCache = {};

async function keys(fetch, now, cache, force) {
  if (!force && cache.keys && cache.until > now()) return cache.keys;
  const r = await fetch(JWKS_URL);
  if (!r.ok) throw new Error(`key fetch failed (${r.status})`); // Google's outage, not a bad token: answer 503
  const age = /max-age=(\d+)/.exec(r.headers.get("cache-control") || "");
  cache.keys = (await r.json()).keys || [];
  cache.until = now() + (age ? Number(age[1]) * 1000 : 3_600_000);
  return cache.keys;
}

export async function verifyIdToken(token, projectId, { fetch = globalThis.fetch, now = Date.now, cache = moduleCache } = {}) {
  const parts = typeof token === "string" ? token.split(".") : [];
  if (parts.length !== 3 || parts.some((p) => !p)) throw new AuthError("malformed token");
  let header, payload;
  try { header = parsePart(parts[0]); payload = parsePart(parts[1]); } catch { throw new AuthError("malformed token"); }
  if (header.alg !== "RS256" || !header.kid) throw new AuthError("unexpected algorithm");

  let jwk = (await keys(fetch, now, cache, false)).find((k) => k.kid === header.kid);
  if (!jwk) jwk = (await keys(fetch, now, cache, true)).find((k) => k.kid === header.kid); // key rotation
  if (!jwk) throw new AuthError("unknown key");

  const key = await crypto.subtle.importKey("jwk", { kty: jwk.kty, n: jwk.n, e: jwk.e, alg: "RS256", ext: true }, RS256, false, ["verify"]);
  const ok = await crypto.subtle.verify(RS256, key, b64urlDecode(parts[2]), utf8(`${parts[0]}.${parts[1]}`));
  if (!ok) throw new AuthError("bad signature");

  const t = Math.floor(now() / 1000);
  if (payload.aud !== projectId) throw new AuthError("wrong audience");
  if (payload.iss !== `https://securetoken.google.com/${projectId}`) throw new AuthError("wrong issuer");
  if (typeof payload.exp !== "number" || payload.exp <= t) throw new AuthError("expired");
  if (typeof payload.iat !== "number" || payload.iat > t + 300) throw new AuthError("issued in the future");
  if (typeof payload.sub !== "string" || !payload.sub) throw new AuthError("no subject");
  return payload.sub;
}
