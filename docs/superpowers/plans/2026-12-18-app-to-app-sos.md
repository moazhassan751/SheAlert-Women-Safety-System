# App-to-app SOS alerts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every SOS goes out by SMS (unchanged) **and** as a full-screen alarm in the SheAlert app of every linked contact, with location updates and a "safe now" message.

**Architecture:** The app signs in to Firebase anonymously and talks only to a Cloudflare Worker. The Worker verifies the
Firebase sign-in token, keeps links/codes/devices in Firestore (REST, service account) and sends high-priority Firebase
Cloud Messaging (HTTP v1). The receiving app shows a full-screen alert activity. Firebase stays on the free Spark plan.

**Tech Stack:** Kotlin + Compose (existing app), Firebase Auth + Messaging (Android SDK, BOM), Cloudflare Worker (plain
JavaScript ES modules, WebCrypto), `node --test` for Worker tests, `wrangler` 4 for deploy.

**Spec:** `docs/superpowers/specs/2026-12-18-app-to-app-sos-design.md`

## Global Constraints

- SMS behaviour and timing are unchanged; the app alert runs on its own thread and can never delay or block the SMS.
- No card on any account: Firebase Spark plan, Cloudflare free plan. The app never talks to Firestore directly; Firestore rules deny all (production mode, already set).
- The service-account key is only a Worker secret (`SERVICE_ACCOUNT`). Never in git, never in the app, never printed.
- Test mode (default on): SMS not sent (as today); app alerts ARE sent with `test=true` and shown with a "TEST" banner.
- Codes: 6 characters from `23456789ABCDEFGHJKMNPQRSTUVWXYZ`, shown as `K7P-Q2M`, valid 15 minutes, single use.
- At most 10 alert requests per minute per sender; alert records deleted after 7 days (daily cron `0 3 * * *`).
- Work on branch `app/app-to-app-alerts` from `main`. Commits have **no Co-Authored-By line**. Do not push until the user asks.
- Never commit: model assets in `app/src/main/assets/`, `server/node_modules/`, any service-account JSON.

## Review Focus

1. **Sender has no internet during an SOS** → SMS goes at once; app alert logs "App alert failed … SMS sent" and retries once after 30 s. (Task 5 test `failedSendRetriesOnceAndNeverThrows`.)
2. **Receiver reinstalled the app / stale messaging token** → FCM answers UNREGISTERED; Worker drops that token, reports `sent 1 of 2`; sender log says so. (Task 2 test `alert_counts_unregistered_tokens_as_not_sent`.)
3. **Typo, expired or already-used code** → clear message ("Code not found" / "Code expired, ask for a new one"), nothing linked. (Task 2 tests `link_rejects_unknown_code`, `link_rejects_expired_code`, `code_is_single_use`.)
4. **Same contact linked twice, or a person links their own code** → one link only; self-link refused. (Task 2 tests `link_is_idempotent`, `link_rejects_self`.)
5. **SOS stopped while offline** → "safe" uses the same retry; the receiver's alarm keeps ringing until "safe" arrives or they tap "Stop sound". (Task 5 test `safeKindUsesSameRetry`; Task 7 manual check.)

---

### Task 1: Worker foundations: sign-in check, Google access token, Firestore and FCM clients

**Files:**
- Create: `shealert_android/server/package.json` (`"type": "module"`, script `"test": "node --test test/"`), `server/.gitignore` (`node_modules/`, `.wrangler/`, `.dev.vars`)
- Create: `server/src/auth.js`, `server/src/google.js`, `server/src/firestore.js`, `server/src/fcm.js`
- Test: `server/test/auth.test.js`, `server/test/google.test.js`, `server/test/firestore.test.js`, `server/test/fcm.test.js`

**Interfaces:**
- Produces:
  - `verifyIdToken(token: string, projectId: string, {fetch, now}) -> Promise<string uid>`; throws `AuthError` on any failure. Keys from `https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com`, cached by `max-age`. Checks: RS256, known `kid`, `aud == projectId`, `iss == "https://securetoken.google.com/" + projectId`, `exp > now`, `iat <= now + 300`, non-empty `sub`.
  - `getAccessToken(serviceAccount: object, {fetch, now}) -> Promise<string>`: RS256 JWT assertion signed with `private_key`, scope `"https://www.googleapis.com/auth/datastore https://www.googleapis.com/auth/firebase.messaging"`, exchanged at `https://oauth2.googleapis.com/token`; cached until 60 s before expiry.
  - `class Firestore(projectId, tokenFn, fetch)`: `get(path) -> object|null`, `set(path, obj)`, `delete(path)`, `where(collection, field, value) -> [{id, data}]`, `olderThan(collection, field, ms) -> [id]`. Plain JS objects in/out; `encode(obj)`/`decode(fields)` exported for strings, integers, doubles, booleans, null.
  - `sendFcm(projectId, tokenFn, fetch, fcmToken, data: Record<string,string>) -> Promise<"ok"|"unregistered"|"error">`: POST `https://fcm.googleapis.com/v1/projects/{id}/messages:send` with `android: {priority: "HIGH", ttl: "3600s"}` and data only.

- [ ] **Step 1: Write the failing tests**
  - `auth.test.js`: generate an RS256 key pair with `crypto.subtle`, serve its JWK from a fake fetch, sign tokens in the test. `accepts_valid_token` returns the `sub`; `rejects_expired`, `rejects_wrong_audience`, `rejects_wrong_issuer`, `rejects_unknown_kid`, `rejects_bad_signature` each throw `AuthError`.
  - `google.test.js`: `exchanges_signed_assertion` (fake token endpoint receives `grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer` and an assertion whose payload has the scope above and `aud == "https://oauth2.googleapis.com/token"`); `caches_until_near_expiry` (second call within 59 min makes no request; after 3541 s it requests again).
  - `firestore.test.js`: `encode_decode_round_trip` for `{s:"a", n:3, d:1.5, b:true, z:null}`; `get_missing_returns_null` (fake 404).
  - `fcm.test.js`: `sends_high_priority_data`; `maps_404_UNREGISTERED_to_unregistered`; `maps_500_to_error`.

- [ ] **Step 2: Run them to see them fail**
  Run: `cd shealert_android/server && npm test` · Expected: FAIL (modules missing).

- [ ] **Step 3: Implement the four modules** with the signatures above; only WebCrypto and `fetch`, no npm runtime dependencies.

- [ ] **Step 4: Run tests** · Run: `npm test` · Expected: all pass.

- [ ] **Step 5: Commit** · `git add shealert_android/server && git commit -m "feat(server): sign-in check, Google token, Firestore and FCM clients for app alerts"`

### Task 2: Worker endpoints, rate limit and cleanup

**Files:**
- Create: `server/src/handlers.js`, `server/src/codes.js`, `server/src/index.js`, `server/wrangler.toml`
- Test: `server/test/handlers.test.js`, `server/test/codes.test.js`, `server/test/index.test.js`

**Interfaces:**
- Consumes: Task 1 (`verifyIdToken`, `getAccessToken`, `Firestore`, `sendFcm`).
- Produces (HTTP, all `POST`, JSON, header `Authorization: Bearer <Firebase ID token>`), the app's only server contract:
  - `/v1/register` `{fcmToken, name, phone}` → `{ok:true}`; writes `devices/{uid}`.
  - `/v1/code` `{}` → `{code:"K7PQ2M", expiresAt:<ms>}`; writes `codes/{code}` `{uid, name, expiresAt}`.
  - `/v1/link` `{code}` → `{receiverUid, receiverName}`; writes `links/{senderUid}_{receiverUid}`, deletes the code, sends FCM `{type:"linked", senderUid, senderName}` to the receiver. Errors: 404 `code_not_found`, 410 `code_expired`, 400 `self_link`.
  - `/v1/unlink` `{otherUid}` → `{ok:true}`; deletes both `links/{uid}_{otherUid}` and `links/{otherUid}_{uid}`.
  - `/v1/alert` `{kind:"start"|"update"|"safe", reason, time, lat?, lng?, acc?, test}` → `{sent, total}`; FCM data `{type:"sos", kind, senderUid, senderName, senderPhone, reason, time, lat, lng, acc, test:"1"|"0"}` (all strings, missing location = empty strings) to every linked receiver; writes `alerts/{auto}`; 429 `rate_limited` above 10/min (`rate/{uid}` `{windowStart, count}`).
  - Errors are `{error:"<code>"}`; 401 `unauthorized` for a bad token, 400 `bad_request` for missing fields.
  - `scheduled()` deletes `alerts` with `createdAt` older than 7 days and expired `codes`.
- `codes.js`: `ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"`, `newCode(randomBytes) -> string` (6 chars).
- `handlers.js`: `makeHandlers({db, fcm, now, random})` returning `{register, code, link, unlink, alert, cleanup}`, each `(uid, body) -> {status, json}`; `index.js` only routes, authenticates and builds the deps from `env.SERVICE_ACCOUNT` (JSON string) and `env.PROJECT_ID`.
- `wrangler.toml`: `name = "shealert-alerts"`, `main = "src/index.js"`, `compatibility_date = "2026-12-01"`, `[vars] PROJECT_ID = "shealert-ebcb5"`, `[triggers] crons = ["0 3 * * *"]`.

- [ ] **Step 1: Write the failing tests** with an in-memory fake `db` and a recording fake `fcm`:
  `register_stores_device`; `code_has_6_chars_from_alphabet_and_15_min_expiry`; `link_creates_link_and_notifies_receiver`;
  `link_rejects_unknown_code` (404); `link_rejects_expired_code` (410, nothing written); `code_is_single_use` (second link → 404);
  `link_is_idempotent` (same pair twice → one link doc); `link_rejects_self` (400); `unlink_removes_both_directions`;
  `alert_sends_to_every_linked_receiver` (`{sent:2,total:2}`, data has `type:"sos"`, `test:"1"` when `test:true`);
  `alert_counts_unregistered_tokens_as_not_sent` (`{sent:1,total:2}` and that device's `fcmToken` cleared);
  `alert_with_no_links_returns_zero` (`{sent:0,total:0}`); `alert_rate_limited_after_10_per_minute` (11th → 429; after 60 s ok);
  `alert_rejects_unknown_kind` (400); `cleanup_deletes_old_alerts_and_expired_codes`.
  `index.test.js`: `missing_bearer_is_401`, `unknown_path_is_404`, `routes_alert_to_handler`.

- [ ] **Step 2: Run** · `npm test` · Expected: FAIL.
- [ ] **Step 3: Implement** `codes.js`, `handlers.js`, `index.js`, `wrangler.toml` to the contract above.
- [ ] **Step 4: Run** · `npm test` · Expected: all pass.
- [ ] **Step 5: Commit** · `git commit -m "feat(server): link codes, SOS fan-out, rate limit and cleanup endpoints"` (by path: `shealert_android/server`).

### Task 3: Deploy the Worker and smoke-test it against the real project

**Files:**
- Create: `server/scripts/smoke.mjs` (anonymous sign-up via `https://identitytoolkit.googleapis.com/v1/accounts:signUp?key=<api key from app/google-services.json>`, then `register` → `code` → second user `link` → `alert` with `test:true` → `unlink`; prints each status)
- Create: `shealert_android/firebase/firestore.rules` (`allow read, write: if false;`, documentation of the console setting)
- Modify: `shealert_android/README.md` (section "App alerts server": deploy, secret, smoke test)

- [ ] **Step 1: Owner step:** user runs `npx wrangler@4 login` in `shealert_android/server` (browser opens, click Allow).
- [ ] **Step 2: Load the secret** from the key file in Downloads without printing it: `npx wrangler@4 secret put SERVICE_ACCOUNT < "<path to key json>"`. Expected: "Success".
- [ ] **Step 3: Deploy** · `npx wrangler@4 deploy` · Expected: prints `https://shealert-alerts.<subdomain>.workers.dev`. Record that URL.
- [ ] **Step 4: Smoke test** · `node scripts/smoke.mjs <worker url>` · Expected: register 200, code 200, link 200, alert 200 `{sent:0,total:1}` or `{sent:1,...}` (test users have fake FCM tokens, so `sent` may be 0 and the token gets cleared), unlink 200; a call without token → 401.
- [ ] **Step 5: Tell the user** they may now delete the key file from Downloads. Commit `scripts/`, `firestore.rules`, README.

### Task 4: App plumbing: Firebase, settings, contacts with links, pure payload helpers

**Files:**
- Modify: `shealert_android/build.gradle.kts` (plugin `com.google.gms.google-services` version `4.4.2` apply false), `app/build.gradle.kts` (apply it; `buildFeatures { buildConfig = true }`; `buildConfigField("String", "WORKER_URL", "\"${project.property("shealert.workerUrl")}\"")`; `implementation(platform("com.google.firebase:firebase-bom:33.7.0"))`, `firebase-auth`, `firebase-messaging`)
- Modify: `shealert_android/gradle.properties` (`shealert.workerUrl=<url from Task 3>`), `app/src/main/AndroidManifest.xml` (`INTERNET`)
- Commit: `app/google-services.json` (spec 5.3)
- Modify: `Store.kt` (`Contact(name, number, linkedUid: String? = null)`; extract pure `contactsToJson(List<Contact>): String` / `contactsFromJson(String): List<Contact>`; new `alertSenders: MutableStateFlow<List<AlertSender>>` in `alert_senders.json`, `data class AlertSender(uid: String, name: String)`)
- Modify: `AppState.kt` (`Settings.userPhone: String`, key `user_phone`)
- Create: `AlertPayload.kt` (pure), `LinkCode.kt` (pure)
- Test: `app/src/test/java/com/shealert/app/AlertPayloadTest.kt`, `LinkCodeTest.kt`, extend `StoreTest.kt`

**Interfaces:**
- Produces:
  - `enum class AlertKind { START, UPDATE, SAFE }` (wire value = lowercase name)
  - `alertRequestJson(kind: AlertKind, reason: String, time: String, loc: Location?, test: Boolean): JSONObject` (lat/lng/acc omitted when `loc == null`)
  - `data class IncomingAlert(senderUid, senderName, senderPhone, kind: AlertKind, reason: String, time: String, lat: Double?, lng: Double?, accM: Double?, test: Boolean)` and `parseIncoming(data: Map<String, String>): IncomingAlert?` (null unless `type == "sos"` and kind known); `IncomingAlert.mapUrl(): String?` = `https://maps.google.com/?q=%.6f,%.6f`
  - `formatCode(raw: String): String` (`"K7PQ2M"` → `"K7P-Q2M"`), `normalizeCode(input: String): String?` (strips spaces/dashes, uppercases, null unless 6 chars from the alphabet)

- [ ] **Step 1: Failing tests:**
  `AlertPayloadTest`: `requestHasKindReasonTimeAndTestFlag`; `requestOmitsLocationWhenNull`; `parseIncomingReadsAllFields` (`lat "24.86"` → `24.86`, `test "1"` → true); `parseIncomingIgnoresOtherTypes` (`type "linked"` → null); `parseIncomingEmptyLocationIsNull`; `mapUrlUsesSixDecimals`.
  `LinkCodeTest`: `formatsWithDash`; `normalizeAcceptsLowercaseAndDash` (`" k7p-q2m "` → `"K7PQ2M"`); `normalizeRejectsAmbiguousLetters` (`"K7P-Q0M"` → null, `O/0/1/I/L` excluded); `normalizeRejectsWrongLength`.
  `StoreTest`: `contactsJsonRoundTripKeepsLinkedUid`; `oldContactsJsonWithoutLinkedUidStillLoads`.
  (Location in tests: `android.location.Location` returns defaults under `unitTests.isReturnDefaultValues`; pass `null` or use a small `LatLngAcc` holder if needed: the implementer's call.)
- [ ] **Step 2: Run** · `gradlew testDebugUnitTest` · Expected: FAIL to compile.
- [ ] **Step 3: Implement** the files above.
- [ ] **Step 4: Run** · `gradlew testDebugUnitTest assembleDebug` · Expected: BUILD SUCCESSFUL, all tests pass (15 old + new).
- [ ] **Step 5: Commit** · `git commit -m "feat(app): Firebase setup, linked contacts and alert payload helpers"` (by path).

### Task 5: Cloud client, registration and sending alerts with the SOS

**Files:**
- Create: `Cloud.kt`, `AppAlertSender.kt`
- Modify: `SosSender.kt` (after the location is known, hand the same `loc` to `AppAlertSender` before the SMS branch; nothing else changes), `SosController.kt` (`stop()` sends `AlertKind.SAFE`), `MainActivity.kt` (`Cloud.registerInBackground(this)` in `onCreate`)
- Test: `app/src/test/java/com/shealert/app/AppAlertSenderTest.kt`

**Interfaces:**
- Consumes: Task 4 (`alertRequestJson`, `AlertKind`, `Store.contacts`, `Settings.userPhone`); Task 2 HTTP contract.
- Produces:
  - `object Cloud`: `suspend fun uid(): String` (anonymous sign-in once), `fun post(path: String, body: JSONObject): Result<JSONObject>` (blocking, `HttpURLConnection`, 10 s timeouts, adds the ID token), `fun registerInBackground(context: Context)` (gets FCM token, posts `/v1/register` with `settings.userName`, `settings.userPhone`), `fun newCode(): Result<Pair<String, Long>>`, `fun link(code: String): Result<Pair<String, String>>` (receiverUid, receiverName; maps 404/410/400 to messages `"Code not found"`, `"Code expired, ask for a new one"`, `"That is your own code"`), `fun unlink(otherUid: String): Result<Unit>`.
  - `class AppAlertSender(transport: (JSONObject) -> Result<JSONObject>, schedule: (delayMs: Long, block: () -> Unit) -> Unit, log: (String) -> Unit, hasLinks: () -> Boolean)` with `fun send(kind: AlertKind, reason: String, time: String, loc: Location?, test: Boolean)`; production instance built in `SosSender` from `Cloud.post("/v1/alert", …)`, a single-thread executor and `AppState.log`.
- Log texts (exact): `"App alert sent to $sent of $total linked contact(s)"`, `"App alert failed (${reason}); SMS is not affected. Retrying in 30 s"`, `"App alert failed again (${reason})"`.

- [ ] **Step 1: Failing tests** (fake transport and immediate fake scheduler): `noLinksSendsNothing`; `successLogsSentOfTotal`; `failedSendRetriesOnceAndNeverThrows` (transport fails twice → exactly 2 calls, 2 log lines, no exception, retry delay 30 000 ms); `safeKindUsesSameRetry`; `testFlagPassedThrough`.
- [ ] **Step 2: Run** · Expected: FAIL.
- [ ] **Step 3: Implement** `Cloud.kt`, `AppAlertSender.kt`, the two-line hooks in `SosSender`/`SosController`, registration in `MainActivity`.
- [ ] **Step 4: Run** · `gradlew testDebugUnitTest assembleDebug` · Expected: all pass, including the unchanged `sosMessageTexts`.
- [ ] **Step 5: Commit** · `git commit -m "feat(app): send SOS to linked SheAlert apps alongside the SMS"`

### Task 6: Receiving: messaging service, full-screen alert, link screens

**Files:**
- Create: `AlertMessagingService.kt`, `IncomingAlertActivity.kt`, `IncomingAlerts.kt` (in-memory `StateFlow<IncomingAlert?>` + last alert persisted to `incoming.json`)
- Modify: `AndroidManifest.xml` (service with `com.google.firebase.MESSAGING_EVENT`; activity `showWhenLocked`, `turnScreenOn`, `launchMode="singleTask"`), `MonitorService.kt` (only if channel creation is shared; otherwise create channel `CH_INCOMING = "incoming_sos"` in `AlertMessagingService`), `Screens.kt` (ContactsScreen: per-contact chip "Link app" / "App linked ✓"; `LinkAppDialog`; section "Receive alerts from someone" with code display, 15:00 countdown, Share button, and list of `Store.alertSenders` with Remove), `Onboarding.kt` ("Your phone number" field → `Settings.userPhone`; privacy line now says location leaves the phone only during an SOS, only to linked contacts), `Store.kt` doc comment (same correction to "nothing leaves the phone")

**Interfaces:**
- Consumes: Task 4 (`parseIncoming`, `IncomingAlert`, `formatCode`, `normalizeCode`, `AlertSender`), Task 5 (`Cloud.newCode/link/unlink`, `Cloud.registerInBackground`).
- Behaviour:
  - `onNewToken` → `Cloud.registerInBackground`.
  - `type "sos"`, kind START → store alert, show notification on `CH_INCOMING` (IMPORTANCE_HIGH, alarm audio attributes) with `setFullScreenIntent(IncomingAlertActivity)`, category `CALL`/`ALARM`; activity starts the existing `Siren` (alarm stream, loops). UPDATE → update stored alert (activity recomposes, map link changes). SAFE → stop siren, notification "<name> is safe now (<time>)", activity shows a green "Safe now" state.
  - `type "linked"` → add `AlertSender(senderUid, senderName)`, notification "You will now receive SOS alerts from <name>".
  - Activity buttons: **Open map** (`ACTION_VIEW` on `mapUrl()`; hidden when no location), **Call <name>** (hidden when phone blank), **Call 15**, **Stop sound** (stops siren only). Red "TEST" banner when `test`.
  - Android 14+: if `NotificationManager.canUseFullScreenIntent()` is false, Contacts → "Receive alerts" section shows a button "Allow full-screen alerts" opening `Settings.ACTION_MANAGE_APP_USE_FULL_SCREEN_INTENT`.
- Wording follows the app's existing tone; layout uses existing components (`SectionCard`, `InfoRow`, `Avatar`); the visual redesign plan restyles them later.

- [ ] **Step 1: Build** · `gradlew assembleDebug` after each file · Expected: BUILD SUCCESSFUL. (Pure logic is already tested in Tasks 4-5; this task is UI and Android glue, checked in Task 7.)
- [ ] **Step 2: Run all unit tests** · `gradlew testDebugUnitTest` · Expected: all pass.
- [ ] **Step 3: Commit** · `git commit -m "feat(app): full-screen incoming SOS, link and receive-alerts screens"`

### Task 7: End-to-end check on the emulator, docs

**Files:**
- Modify: `shealert_android/README.md` (how linking works, what the contact sees, test mode), `docs/FUSION_AND_PHONE_RESULTS.md` section 4 row "App alerts", `CHANGELOG.md`, spec status → "built, emulator-tested"

- [ ] **Step 1: Receiver on emulator.** Install, onboard, Contacts → "Receive alerts" → code shown. Run `node server/scripts/smoke.mjs <url> --link <code> --alert start` (script acts as sender). Expected: emulator shows the full-screen red alert with "TEST" banner and siren, **also with the app closed and the screen off** (`adb shell input keyevent 26` before sending). Then `--alert update` (map link changes) and `--alert safe` (siren stops, "safe now").
- [ ] **Step 2: Sender on emulator.** Smoke script prints a code from a scripted receiver; type it on the emulator's contact → "App linked ✓". Trigger Demo → "Strong scream". Expected: activity log shows the unchanged TEST MODE SMS line **and** `App alert sent to 1 of 1 linked contact(s)` (fake token may give `0 of 1`; the Worker response is the check).
- [ ] **Step 3: Offline sender.** `adb shell svc wifi disable; adb shell svc data disable`, trigger SOS. Expected: SMS line logged immediately; `App alert failed (...); SMS is not affected. Retrying in 30 s`; re-enable network; second attempt result logged.
- [ ] **Step 4: Bad codes.** Type a wrong code → "Code not found"; reuse a used code → "Code not found"; wait 15 min or use an expired test code → "Code expired, ask for a new one".
- [ ] **Step 5: Full test suites** · `gradlew testDebugUnitTest` and `npm test` in `server/` · Expected: all pass. Repo `pytest` still 206 passed (nothing Python changed).
- [ ] **Step 6: Commit docs** · `git commit -m "docs(app): app-to-app SOS alerts: setup, behaviour, emulator check"`

## After this plan

The visual redesign (new logo and tagline "Because every woman deserves to feel safe", colours, typography, motion,
every screen including the new alert screens) gets its own short design and plan, executed right after this one.
