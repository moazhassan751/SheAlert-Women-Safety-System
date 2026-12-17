package com.shealert.app

import android.content.Context
import com.google.android.gms.tasks.Tasks
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.messaging.FirebaseMessaging
import com.google.firebase.FirebaseNetworkException
import java.util.concurrent.TimeoutException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** Server error with a message a person can read. */
class CloudError(message: String) : Exception(message)

/**
 * The app's only connection to the alerts server (server/, a Cloudflare Worker). Every call is blocking: call it off
 * the main thread. The phone signs in to Firebase anonymously once; the server checks that sign-in on every call.
 */
object Cloud {
    private val bg = Executors.newSingleThreadExecutor()

    private fun idToken(): String {
        val auth = FirebaseAuth.getInstance()
        val user = auth.currentUser ?: Tasks.await(auth.signInAnonymously(), 20, TimeUnit.SECONDS).user
            ?: throw CloudError("sign-in failed")
        return Tasks.await(user.getIdToken(false), 20, TimeUnit.SECONDS).token ?: throw CloudError("sign-in failed")
    }

    fun uid(): String? = FirebaseAuth.getInstance().currentUser?.uid

    /** POST /v1/<path> with the sign-in token; error codes become readable messages. */
    fun post(path: String, body: JSONObject): Result<JSONObject> = runCatching {
        val token = try { idToken() } catch (e: Exception) { throw CloudError(signInMessage(e)) }
        val c = (URL(BuildConfig.WORKER_URL.trimEnd('/') + path).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"; connectTimeout = 10_000; readTimeout = 10_000; doOutput = true
            setRequestProperty("content-type", "application/json"); setRequestProperty("authorization", "Bearer $token")
        }
        try {
            c.outputStream.use { it.write(body.toString().toByteArray()) }
            val code = c.responseCode
            val text = (if (code in 200..299) c.inputStream else c.errorStream)?.bufferedReader()?.use { it.readText() }.orEmpty()
            val json = runCatching { JSONObject(text) }.getOrDefault(JSONObject())
            if (code !in 200..299) throw CloudError(messageFor(code, json.optString("error")))
            json
        } catch (e: IOException) {
            throw CloudError("no internet")
        } finally {
            c.disconnect()
        }
    }

    /** Why signing in failed, in the user's words: anything caused by the network is "no internet". */
    internal fun signInMessage(e: Throwable): String =
        if (generateSequence(e) { it.cause }.any { it is IOException || it is FirebaseNetworkException || it is TimeoutException }) "no internet"
        else "sign-in failed"

    internal fun messageFor(status: Int, error: String): String = when {
        error == "code_not_found" -> "Code not found"
        error == "code_expired" -> "Code expired, ask for a new one"
        error == "self_link" -> "That is your own code"
        status == 429 -> "Too many tries, please wait a few minutes"
        status == 401 -> "Sign-in failed"
        else -> "Server error ($status)"
    }

    /** Sign in, get this phone's messaging token and tell the server (name and phone travel with alerts). */
    fun registerInBackground(context: Context) {
        val settings = Settings(context.applicationContext)
        bg.execute {
            runCatching {
                val fcm = Tasks.await(FirebaseMessaging.getInstance().token, 20, TimeUnit.SECONDS)
                post("/v1/register", JSONObject().put("fcmToken", fcm).put("name", settings.userName).put("phone", settings.userPhone)).getOrThrow()
            }.onFailure { AppState.log("App alerts: could not register this phone (${it.message})") }
            flushUnlinks(context)
            syncLinks(context)
        }
    }

    private var queue: UnlinkQueue? = null

    @Synchronized private fun unlinks(context: Context): UnlinkQueue =
        queue ?: UnlinkQueue(File(context.applicationContext.filesDir, "pending_unlinks.json")) { unlink(it) }.also { queue = it }

    /** Removes the link on the server now, or as soon as the phone is online again (kept across restarts). */
    fun unlinkLater(context: Context, otherUid: String) {
        val q = unlinks(context)
        q.add(otherUid)
        bg.execute { q.flush() }
    }

    fun isUnlinking(context: Context, uid: String) = uid in unlinks(context).pending()

    /** Makes "App linked" badges and the senders list match the server (call off the main thread). */
    fun syncLinks(context: Context) {
        post("/v1/links", JSONObject()).onSuccess { r ->
            fun list(key: String) = r.optJSONArray(key)?.let { a -> List(a.length()) { a.getJSONObject(it) } }.orEmpty()
                .map { AlertSender(it.getString("uid"), it.optString("name")) }
            Store.load(context)
            val (contacts, senders) = reconcileLinks(Store.contacts.value, list("sending").map { it.uid }.toSet(), list("receiving"),
                unlinks(context).pending().toSet())
            if (contacts != Store.contacts.value) Store.setContacts(contacts)
            if (senders != Store.alertSenders.value) Store.setAlertSenders(senders)
        }
    }

    /** Sends any unlinks still owed (call off the main thread). */
    fun flushUnlinks(context: Context) {
        val q = unlinks(context)
        if (q.pending().isNotEmpty()) q.flush()
    }

    /** A code for someone to type, so their SOS reaches this phone: (code, expires at ms). */
    fun newCode(): Result<Pair<String, Long>> = post("/v1/code", JSONObject()).map { it.getString("code") to it.getLong("expiresAt") }

    /** Link a contact's app by the code it shows: (their uid, their name). */
    fun link(code: String): Result<Pair<String, String>> {
        val c = normalizeCode(code) ?: return Result.failure(CloudError("Code not found"))
        return post("/v1/link", JSONObject().put("code", c)).map { it.getString("receiverUid") to it.optString("receiverName") }
    }

    fun unlink(otherUid: String): Result<Unit> = post("/v1/unlink", JSONObject().put("otherUid", otherUid)).map { }
}
