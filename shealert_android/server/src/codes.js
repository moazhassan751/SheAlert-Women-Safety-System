// Link codes: 6 characters without look-alikes (no 0/O, 1/I/L), shown to people as K7P-Q2M.
export const ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ";

export const newCode = (bytes) => Array.from(bytes.slice(0, 6), (b) => ALPHABET[b % ALPHABET.length]).join("");

export function normalizeCode(input) {
  if (typeof input !== "string") return null;
  const c = input.replace(/[\s-]/g, "").toUpperCase();
  return c.length === 6 && [...c].every((ch) => ALPHABET.includes(ch)) ? c : null;
}
