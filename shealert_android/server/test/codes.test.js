import { test } from "node:test";
import assert from "node:assert/strict";
import { ALPHABET, newCode, normalizeCode } from "../src/codes.js";

test("alphabet_has_no_ambiguous_characters", () => {
  assert.equal(ALPHABET, "23456789ABCDEFGHJKMNPQRSTUVWXYZ");
  for (const c of "01ILO") assert.ok(!ALPHABET.includes(c));
});

test("code_has_6_chars_from_alphabet", () => {
  for (let i = 0; i < 200; i++) {
    const c = newCode(crypto.getRandomValues(new Uint8Array(6)));
    assert.match(c, /^[23456789ABCDEFGHJKMNPQRSTUVWXYZ]{6}$/);
  }
});

test("normalize_accepts_dash_space_lowercase", () => {
  assert.equal(normalizeCode(" k7p-q2m "), "K7PQ2M");
  assert.equal(normalizeCode("K7P Q2M"), "K7PQ2M");
});

test("normalize_rejects_bad_input", () => {
  assert.equal(normalizeCode("K7P-Q0M"), null);
  assert.equal(normalizeCode("K7PQ2"), null);
  assert.equal(normalizeCode(42), null);
});
