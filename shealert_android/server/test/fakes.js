// In-memory stand-ins for Firestore and Cloud Messaging, used by the handler tests.
export function fakeDb() {
  const docs = new Map();
  return {
    docs,
    async get(path) { return docs.has(path) ? { ...docs.get(path) } : null; },
    async set(path, obj) { docs.set(path, { ...obj }); },
    async delete(path) { docs.delete(path); },
    async increment(path, field, extra = {}) {
      await null; // like the network: other calls may run before this one
      const d = { ...(docs.get(path) || {}), ...extra };
      d[field] = (d[field] || 0) + 1;
      docs.set(path, d);
      return d[field];
    },
    async where(collection, field, value) {
      return [...docs].filter(([p, d]) => p.startsWith(`${collection}/`) && d[field] === value)
        .map(([p, d]) => ({ id: p.slice(collection.length + 1), data: { ...d } }));
    },
    async olderThan(collection, field, ms) {
      return [...docs].filter(([p, d]) => p.startsWith(`${collection}/`) && d[field] < ms).map(([p]) => p.slice(collection.length + 1));
    },
    paths(prefix) { return [...docs.keys()].filter((p) => p.startsWith(prefix)); },
  };
}

/** results: token -> "ok" | "unregistered" | "error" (default "ok") */
export function fakeFcm(results = {}) {
  const sent = [];
  const f = async (token, data) => { sent.push({ token, data }); return results[token] ?? "ok"; };
  f.sent = sent;
  return f;
}

export function clock(start = 1_800_000_000_000) {
  let t = start;
  return { now: () => t, advance: (ms) => { t += ms; } };
}

let seed = 1;
export const random = (n) => Uint8Array.from({ length: n }, () => (seed = (seed * 1103515245 + 12345) % 2147483648) >>> 16 & 255);
