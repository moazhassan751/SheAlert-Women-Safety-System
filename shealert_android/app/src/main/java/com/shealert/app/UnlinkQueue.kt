package com.shealert.app

import org.json.JSONArray
import java.io.File

/**
 * Unlinks still owed to the server. Removing a link works on the phone at once; the server copy is removed when the
 * phone is next online (this list survives restarts), so an offline "Stop alerts" cannot leave the link in place.
 */
class UnlinkQueue(private val file: File, private val transport: (otherUid: String) -> Result<Unit>) {
    @Synchronized fun pending(): List<String> = runCatching {
        val a = JSONArray(file.readText()); List(a.length()) { a.getString(it) }
    }.getOrDefault(emptyList())

    @Synchronized fun add(uid: String) { save((pending() + uid).distinct()) }

    /** Tries every owed unlink once; returns how many are still owed. */
    @Synchronized fun flush(): Int {
        val left = pending().filter { uid -> runCatching { transport(uid).getOrThrow() }.isFailure }
        save(left)
        return left.size
    }

    private fun save(uids: List<String>) { file.writeText(JSONArray(uids).toString()) }
}
