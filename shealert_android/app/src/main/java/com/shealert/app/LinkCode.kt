package com.shealert.app

import java.util.Locale

/** Link codes, same rules as the server (server/src/codes.js): 6 characters without look-alikes. */
const val CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"

/** "K7PQ2M" -> "K7P-Q2M", for reading aloud or typing. */
fun formatCode(raw: String): String = if (raw.length == 6) "${raw.substring(0, 3)}-${raw.substring(3)}" else raw

/** What a person typed -> the code, or null if it cannot be one. */
fun normalizeCode(input: String): String? {
    val c = input.filterNot { it == '-' || it.isWhitespace() }.uppercase(Locale.US)
    return c.takeIf { it.length == 6 && it.all { ch -> ch in CODE_ALPHABET } }
}
