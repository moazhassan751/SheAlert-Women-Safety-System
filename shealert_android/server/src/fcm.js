// Sends one high-priority data message by Firebase Cloud Messaging (HTTP v1).

export async function sendFcm(projectId, tokenFn, fetch, fcmToken, data) {
  try {
    const r = await fetch(`https://fcm.googleapis.com/v1/projects/${projectId}/messages:send`, {
      method: "POST",
      headers: { authorization: `Bearer ${await tokenFn()}`, "content-type": "application/json" },
      body: JSON.stringify({ message: { token: fcmToken, data, android: { priority: "HIGH", ttl: "3600s" } } }),
    });
    if (r.ok) return "ok";
    const err = (await r.json().catch(() => ({}))).error || {};
    const codes = (err.details || []).map((d) => d.errorCode);
    return codes.includes("UNREGISTERED") ? "unregistered" : "error";
  } catch {
    return "error";
  }
}
