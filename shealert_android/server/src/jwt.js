// Small JWT helpers shared by auth.js (verify Firebase ID tokens) and google.js (sign service-account assertions).
const enc = new TextEncoder();
const dec = new TextDecoder();

export function b64urlEncode(bytes) {
  let s = "";
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function b64urlDecode(text) {
  const s = atob(text.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((text.length + 3) % 4));
  return Uint8Array.from(s, (c) => c.charCodeAt(0));
}

export const jsonPart = (obj) => b64urlEncode(enc.encode(JSON.stringify(obj)));
export const parsePart = (part) => JSON.parse(dec.decode(b64urlDecode(part)));
export const utf8 = (s) => enc.encode(s);

export const RS256 = { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" };
