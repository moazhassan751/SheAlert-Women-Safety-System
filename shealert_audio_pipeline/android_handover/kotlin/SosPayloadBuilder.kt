package com.shealert.ai

import org.json.JSONObject

/**
 * SheAlert Emergency SOS Dispatch Package Builder (Module 8, FR-8.1).
 *
 * Assembles the standardized JSON telemetry payload transmitted via Firebase Cloud Messaging (FCM)
 * to trusted contacts, and formats the direct SMS cellular fallback string.
 */
class SosPayloadBuilder {

    data class LocationData(
        val latitude: Double,
        val longitude: Double,
        val accuracyMeters: Float
    )

    data class TelemetryData(
        val motionThreat: Float,
        val audioThreat: Float,
        val fusedThreat: Float,
        val batteryPct: Int,
        val triggerReason: String
    )

    /**
     * Builds full JSON payload for FastAPI Backend & FCM Cloud Notification.
     */
    fun buildFcmJsonPayload(
        userId: String,
        location: LocationData,
        telemetry: TelemetryData,
        audioSnippetBase64: String?,
        cameraSnapshotBase64: String?
    ): String {
        val root = JSONObject().apply {
            put("event_type", "EMERGENCY_SOS_AUTONOMOUS_TRIGGER")
            put("user_id", userId)
            put("timestamp_utc", System.currentTimeMillis() / 1000)
            put("location", JSONObject().apply {
                put("lat", location.latitude)
                put("lng", location.longitude)
                put("accuracy_m", location.accuracyMeters)
                put("google_maps_url", "https://maps.google.com/?q=${location.latitude},${location.longitude}")
            })
            put("threat_scores", JSONObject().apply {
                put("motion_threat", telemetry.motionThreat)
                put("audio_threat", telemetry.audioThreat)
                put("fused_threat", telemetry.fusedThreat)
                put("trigger_reason", telemetry.triggerReason)
            })
            put("device_status", JSONObject().apply {
                put("battery_pct", telemetry.batteryPct)
            })
            put("media_telemetry", JSONObject().apply {
                put("has_audio_snippet", audioSnippetBase64 != null)
                if (audioSnippetBase64 != null) put("audio_base64", audioSnippetBase64)
                put("has_camera_snapshot", cameraSnapshotBase64 != null)
                if (cameraSnapshotBase64 != null) put("camera_base64", cameraSnapshotBase64)
            })
        }
        return root.toString(2)
    }

    /**
     * Builds compact SMS fallback string (<= 160 characters) transmitted when FCM ack times out (FR-8.2).
     */
    fun buildSmsFallbackString(userName: String, location: LocationData): String {
        return "EMERGENCY ALERT: $userName may be in danger! Location: https://maps.google.com/?q=${location.latitude},${location.longitude} (Acc: ${location.accuracyMeters.toInt()}m). Please help immediately!"
    }
}
