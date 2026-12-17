package com.shealert.app

import com.google.firebase.messaging.FirebaseMessagingService
import com.google.firebase.messaging.RemoteMessage

/** Receives app alerts from the server (Firebase Cloud Messaging data messages). */
class AlertMessagingService : FirebaseMessagingService() {
    override fun onNewToken(token: String) = Cloud.registerInBackground(this)

    override fun onMessageReceived(message: RemoteMessage) {
        val data = message.data
        when (data["type"]) {
            "sos" -> parseIncoming(data)?.let { IncomingAlerts.receive(this, it) }
            "linked" -> data["senderUid"]?.takeIf { it.isNotBlank() }?.let { IncomingAlerts.linked(this, AlertSender(it, data["senderName"].orEmpty())) }
        }
    }
}
