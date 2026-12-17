// OAuth access token for the service account (Firestore + Cloud Messaging), cached until 60 s before it expires.
import { RS256, b64urlEncode, jsonPart, utf8 } from "./jwt.js";

const SCOPE = "https://www.googleapis.com/auth/datastore https://www.googleapis.com/auth/firebase.messaging";
const TOKEN_URL = "https://oauth2.googleapis.com/token";
const moduleCache = {};

async function importPem(pem) {
  const body = pem.replace(/-----[^-]+-----/g, "").replace(/\s+/g, "");
  const der = Uint8Array.from(atob(body), (c) => c.charCodeAt(0));
  return crypto.subtle.importKey("pkcs8", der, RS256, false, ["sign"]);
}

export async function getAccessToken(sa, { fetch = globalThis.fetch, now = Date.now, cache = moduleCache } = {}) {
  if (cache.token && cache.until > now()) return cache.token;
  const iat = Math.floor(now() / 1000);
  const unsigned = `${jsonPart({ alg: "RS256", typ: "JWT" })}.${jsonPart({ iss: sa.client_email, scope: SCOPE, aud: TOKEN_URL, iat, exp: iat + 3600 })}`;
  const key = await importPem(sa.private_key);
  const sig = new Uint8Array(await crypto.subtle.sign(RS256, key, utf8(unsigned)));
  const r = await fetch(TOKEN_URL, {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer", assertion: `${unsigned}.${b64urlEncode(sig)}` }).toString(),
  });
  if (!r.ok) throw new Error(`token exchange failed (${r.status})`);
  const j = await r.json();
  cache.token = j.access_token;
  cache.until = now() + (Number(j.expires_in) || 3600) * 1000 - 60_000;
  return cache.token;
}
