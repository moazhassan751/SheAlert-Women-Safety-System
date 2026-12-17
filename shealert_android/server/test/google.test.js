import { test } from "node:test";
import assert from "node:assert/strict";
import { getAccessToken } from "../src/google.js";
import { makeSigner, fakeFetch, decodeJwtPart } from "./helpers.js";

const SCOPE = "https://www.googleapis.com/auth/datastore https://www.googleapis.com/auth/firebase.messaging";

async function setup() {
  const s = await makeSigner();
  const sa = { client_email: "bot@shealert-ebcb5.iam.gserviceaccount.com", private_key: s.pem, token_uri: "https://oauth2.googleapis.com/token" };
  let n = 0;
  const fetch = fakeFetch(() => ({ body: { access_token: `tok-${++n}`, expires_in: 3600, token_type: "Bearer" } }));
  let t = 1_800_000_000_000;
  const clock = { now: () => t, advance: (ms) => { t += ms; } };
  return { s, sa, fetch, clock };
}

test("exchanges_signed_assertion", async () => {
  const { s, sa, fetch, clock } = await setup();
  assert.equal(await getAccessToken(sa, { fetch, now: clock.now, cache: {} }), "tok-1");
  const call = fetch.calls[0];
  assert.equal(call.url, "https://oauth2.googleapis.com/token");
  const form = new URLSearchParams(call.init.body);
  assert.equal(form.get("grant_type"), "urn:ietf:params:oauth:grant-type:jwt-bearer");
  const [h, p, sig] = form.get("assertion").split(".");
  const payload = decodeJwtPart(p);
  assert.equal(decodeJwtPart(h).alg, "RS256");
  assert.equal(payload.iss, sa.client_email);
  assert.equal(payload.scope, SCOPE);
  assert.equal(payload.aud, "https://oauth2.googleapis.com/token");
  assert.equal(payload.exp - payload.iat, 3600);
  const ok = await crypto.subtle.verify("RSASSA-PKCS1-v1_5", s.publicKey,
    Buffer.from(sig.replace(/-/g, "+").replace(/_/g, "/"), "base64"), new TextEncoder().encode(`${h}.${p}`));
  assert.ok(ok, "assertion must be signed with the service-account key");
});

test("caches_until_near_expiry", async () => {
  const { sa, fetch, clock } = await setup();
  const cache = {};
  await getAccessToken(sa, { fetch, now: clock.now, cache });
  clock.advance(58 * 60_000); // 3480 s: still cached (refresh at 3540 s)
  assert.equal(await getAccessToken(sa, { fetch, now: clock.now, cache }), "tok-1");
  assert.equal(fetch.calls.length, 1);
  clock.advance(72_000); // 3552 s: inside the last 60 s, refresh
  assert.equal(await getAccessToken(sa, { fetch, now: clock.now, cache }), "tok-2");
  assert.equal(fetch.calls.length, 2);
});

test("throws_when_token_endpoint_fails", async () => {
  const { sa, clock } = await setup();
  const fetch = fakeFetch(() => ({ status: 400, body: { error: "invalid_grant" } }));
  await assert.rejects(getAccessToken(sa, { fetch, now: clock.now, cache: {} }));
});
