// Minimal Firestore REST client: plain objects of strings, numbers, booleans and null.

export function encodeValue(v) {
  if (v === null || v === undefined) return { nullValue: null };
  if (typeof v === "string") return { stringValue: v };
  if (typeof v === "boolean") return { booleanValue: v };
  if (typeof v === "number") return Number.isInteger(v) ? { integerValue: String(v) } : { doubleValue: v };
  throw new TypeError(`unsupported Firestore value: ${typeof v}`);
}

export function decodeValue(v) {
  if ("stringValue" in v) return v.stringValue;
  if ("integerValue" in v) return Number(v.integerValue);
  if ("doubleValue" in v) return Number(v.doubleValue);
  if ("booleanValue" in v) return v.booleanValue;
  return null;
}

export const encode = (obj) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, encodeValue(v)]));
export const decode = (fields = {}) => Object.fromEntries(Object.entries(fields).map(([k, v]) => [k, decodeValue(v)]));

export class Firestore {
  constructor(projectId, tokenFn, fetch = globalThis.fetch) {
    this.root = `projects/${projectId}/databases/(default)/documents`;
    this.base = `https://firestore.googleapis.com/v1/${this.root}`;
    this.tokenFn = tokenFn;
    this.fetch = (...args) => fetch(...args); // unbound: Cloudflare forbids fetch called as a method
  }

  async request(url, method, body) {
    const r = await this.fetch(url, {
      method,
      headers: { authorization: `Bearer ${await this.tokenFn()}`, "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (r.status === 404 && method === "GET") return null;
    if (!r.ok) throw new Error(`Firestore ${method} failed (${r.status})`);
    return r.json();
  }

  async get(path) {
    const doc = await this.request(`${this.base}/${path}`, "GET");
    return doc ? decode(doc.fields) : null;
  }

  async set(path, obj) { await this.request(`${this.base}/${path}`, "PATCH", { fields: encode(obj) }); }

  async delete(path) { await this.request(`${this.base}/${path}`, "DELETE"); }

  /** Adds 1 to a number field in one server-side step (safe when calls overlap); returns the new value. */
  async increment(path, field, extra = {}) {
    const r = await this.request(`${this.base}:commit`, "POST", { writes: [{
      update: { name: `${this.root}/${path}`, fields: encode(extra) },
      updateMask: { fieldPaths: Object.keys(extra) },
      updateTransforms: [{ fieldPath: field, increment: { integerValue: "1" } }],
    }] });
    return Number(r.writeResults[0].transformResults[0].integerValue);
  }

  async query(collection, field, op, value) {
    const rows = await this.request(`${this.base}:runQuery`, "POST", {
      structuredQuery: { from: [{ collectionId: collection }], where: { fieldFilter: { field: { fieldPath: field }, op, value: encodeValue(value) } } },
    });
    return (rows || []).filter((r) => r.document).map((r) => ({ id: r.document.name.split("/").pop(), data: decode(r.document.fields) }));
  }

  where(collection, field, value) { return this.query(collection, field, "EQUAL", value); }

  async olderThan(collection, field, ms) { return (await this.query(collection, field, "LESS_THAN", ms)).map((r) => r.id); }
}
