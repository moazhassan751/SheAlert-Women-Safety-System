# Design: SOS to contacts' SheAlert apps (app-to-app alert)

**Date:** 2026-12-18 · **Status:** built and emulator-tested 2026-12-18 (approach B: no card) · **App:** `shealert_android/` (Mahad's code; agree with him before building)

## 1. Intent

Today an SOS reaches contacts only by SMS (`SosSender.kt`). The user wants every SOS to **also** reach any contact
who has SheAlert installed, as an alert inside the app on that contact's phone. **Both go out on every SOS: SMS and app
alert, independently.** The app alert is harder to miss (full-screen alarm, even on silent) and carries a live map;
the SMS stays as the backup because it works without internet.

## 2. Goals, non-goals, anti-goals

**Goals**
- On SOS: SMS to all contacts (unchanged) **and** an app alert to every contact whose app is linked.
- The contact's phone shows the alert even when SheAlert is closed and the screen is off.
- Location updates during the SOS reach the contact's app; when the user stops the SOS with her PIN, the contact sees "she is safe now".
- Linking a contact is simple and needs no phone-number login.
- Test mode (the default) still works for demos: app alerts are sent but clearly marked TEST; SMS stays unsent as today.

**Non-goals:** WhatsApp; chat between users; iPhone; phone-number sign-in; contacts seeing each other's location outside an SOS.

**Anti-goals (a failure even if it works):**
- The SMS is delayed or blocked because the app alert failed or there is no internet.
- An alert that can be faked by someone who is not linked, or sent to someone who did not agree to receive it.
- Location stored or visible outside an active SOS.

## 3. Constraints

- The app has no internet permission, no account and no server today; contacts are name + number on the phone (`Store.kt`).
- Android 14+: full-screen alerts need the user's permission (`USE_FULL_SCREEN_INTENT`, already declared); Android 13+ needs notification permission (already asked).
- Waking a closed app needs Firebase Cloud Messaging sent from a trusted server, never from the phone (the sending key must not be inside the app).
- Cost must stay 0 rupees, with **no card on any account**: the Firebase project stays on the free Spark plan
  (Google refused the user's card, and the Blaze free trial would stop the server after 90 days).

## 4. Approaches

| Approach | Wakes a closed app | Card | Verdict |
|---|---|---|---|
| A. Firebase (Blaze plan) with Cloud Functions + Firestore + Cloud Messaging | Yes | Yes | Rejected: Google declined the card (OR_BACR2_31); the free trial ends after 90 days |
| **B. Firebase (free Spark plan) + a free Cloudflare Worker as the trusted sender** | Yes | **No** | **Chosen** by the user: never costs money, never expires |
| C. Firebase only, contact's app keeps a live connection open | Only while it runs in the background | No | Rejected: an SOS that may not arrive |

## 5. Design

### 5.1 What the users see

**Contact (receiver), once:** SheAlert → Contacts tab → **"Receive alerts from someone"** → shows a code such as `K7P-Q2M`
(valid 15 minutes, single use) and asks to allow full-screen alerts.

**User (sender), once per contact:** Contacts tab → next to the contact → **"Link app"** → types the code → the row shows
**"App linked ✓"**. Unlinked contacts still get the SMS. Either side can unlink at any time.

**On SOS, on the contact's phone:** full-screen red alarm, loud on the alarm stream (sounds even on silent), with the user's
name, reason in plain words and time; buttons **Open map**, **Call her** (her number as stored in the contact's own app, or
the number she entered in setup), **Call 15**, **Stop sound**. Location updates move the map pin; "TEST" banner in test mode.
When she stops the SOS with her PIN: "Ayesha is safe now (19:58)" and the alarm stops.

### 5.2 How it works

- **Identity:** each install signs in to Firebase **anonymously** (free, no SMS) and registers its messaging token.
- **The server is a Cloudflare Worker** (free plan, 100,000 requests a day). It holds the Firebase service-account key as
  a Worker secret, checks every request's Firebase sign-in token, reads and writes Firestore through its REST API, and
  sends Cloud Messaging through its HTTP v1 API. Endpoints: register token, get code, link, unlink, alert.
- **Linking:** the receiver's app asks the Worker for a code; the sender's app sends the code to the Worker's link
  endpoint, which records the link (sender, receiver, names) and deletes the code.
- **Sending:** `SosController` calls `SosSender` as today **and**, in parallel and independently, a new `AppAlertSender`
  which calls the Worker's alert endpoint (`kind = start | update | safe, reason, location, test`). The Worker looks up the
  sender's links and sends a high-priority Cloud Messaging data message to each receiver. One retry after 30 s on failure;
  the result is written to the event log ("App alert sent to 2 of 2 linked contacts" / "App alert failed: no internet; SMS sent").
- **Receiving:** a messaging service in the app shows the full-screen alert activity and plays the alarm.
- **Security:** Firestore is closed to the apps (rules deny everything); only the Worker, with the service account, reads and
  writes it. The service-account key never goes in git or in the app. Codes expire and are single use.
  A sender can only alert her own linked contacts; at most 10 alerts per minute per sender.
- **Privacy:** location leaves the phone only during an SOS, only to linked contacts; alert records are deleted
  after 7 days by a daily Worker cron job (free). The "nothing leaves the phone" note in `Store.kt` and the onboarding text are updated to say this.

### 5.3 Where the code goes

- App: new `AppAlertSender.kt`, `AlertReceiverService.kt`, `IncomingAlertActivity.kt`, link screens in `Screens.kt`;
  `Contact` gains an optional `linkedUid`; `INTERNET` permission; Firebase libraries.
- Server: `shealert_android/server/` (Cloudflare Worker code, its tests, `wrangler.toml`) deployed with Cloudflare's
  `wrangler` tool; `shealert_android/firebase/firestore.rules` (deny all) deployed once.
- `google-services.json` is committed (Google treats it as non-secret; access is enforced by the server rules) so teammates can build.

### 5.4 Testing

- Unit tests for the pure parts: code format and expiry, alert message building and parsing, contact JSON with `linkedUid`.
- Worker tested locally with Firebase and Cloud Messaging calls faked (link, send, safe, expired code, unlinked sender,
  bad sign-in token, rate limit), then once against the real project.
- End to end on two Android emulators (sender and receiver), then on two real phones: app closed, screen off, silent mode,
  no internet on the sender (SMS must still go).

## 6. Tasks only the owner can do

Done: Firebase project `shealert-ebcb5` and `google-services.json`. Still to do: turn on Anonymous sign-in and the
Firestore database (Mumbai); create a free Cloudflare account (email only); download the Firebase service-account key
to a folder **outside** the repository; log in once with `wrangler` on this laptop (it opens a browser). Claude gives
click-by-click steps.

## 7. Left to the builder

Exact screen layout and wording (following the app's existing style), library versions, the code alphabet,
and how the retry is scheduled.
