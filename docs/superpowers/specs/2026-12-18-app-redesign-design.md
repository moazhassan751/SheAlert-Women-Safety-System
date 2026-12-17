# SheAlert app redesign: brand, logo, splash, screens (2026-12-18)

**Status:** approved by the user ("start the redesign now ... plan search compare and do best"); how was handed to Claude.

## Intent
Make the Android app presentable to an international standard for the FYP panel and real users, built around the
user's own brand: a purple→magenta shield with a woman's profile and a white swoosh, the wordmark **SHEΛLERT**
(SHE in deep indigo, ΛLERT in the brand gradient) and the tagline **"Because every woman deserves to feel safe."**

## What we looked at (research, 2026-12-18)
- Safety-app case studies (Frabe, Save Our Women, India 112 redesign, HER VOYAGE): one obvious SOS action, clear
  confirm/cancel, haptics, red kept for emergencies only, few features on the main screen; the 112 study warns
  against unclear primary vs secondary actions in alerts.
- Phone SOS (Android, iPhone): press-and-hold with visible progress and an easy cancel. SheAlert already does this
  (hold for SOS, PIN to stop) and keeps it.
- Material 3 / Compose: springy motion, expressive shapes, dynamic gradients. Material 3 Expressive is still alpha
  in our Compose BOM, so we stay on stable Material 3 and get the feel with springs and our own shapes.

## Approaches considered
1. **Brand-led refresh of the existing design system (chosen).** The app already has light/dark themes, animations and
   tidy screens (2026-12-14). Replace the palette, type and identity, then polish every screen on top. Lowest risk to
   the safety logic; every screen benefits at once.
2. Rebuild the screens from scratch with a new navigation model: more change, more risk of breaking the SOS flow
   that was tested, little gain the panel would see.
3. Move to Material 3 Expressive alpha: newest look, but alpha APIs in a safety app and a big dependency jump.

## Decisions
- **Logo:** vector, drawn from the user's design (original paths, not traced): shield, profile, swoosh; gradient
  #6D28E8 → #B026D6 → #EC1E86. Used in-app (`ic_logo`), as the adaptive launcher icon (white background, plus a
  themed monochrome version) and as the notification icon.
- **Splash:** AndroidX SplashScreen (works on Android 10+), logo on the theme background, then the app.
- **Wordmark:** drawn in Compose: "SHE" in indigo, "Λ" drawn as a gradient chevron (no font needed), "LERT" in the
  gradient. Tagline under it on Welcome, splash-follow-up and Settings → About.
- **Palette:** taken from the logo. Indigo ink #2A1E5C, purple #7C2AE8, magenta #D6259B; red stays for SOS only.
  Dark theme: deep aubergine backgrounds with lighter purple/pink accents.
- **Type:** Plus Jakarta Sans (SIL Open Font License), bundled; licence kept next to the font.
- **Motion:** spring-based entrances, logo reveal on Welcome, breathing protection hero, haptics on SOS hold.
- **Unchanged:** all detection, alarm, SMS and app-alert logic; the alert and SOS screens stay red; test mode banner.

## Out of scope
New features, navigation changes, Material 3 Expressive alpha, iOS.

## Check
All unit tests green; app builds; screenshots of every screen in light and dark on the emulator; logo readable at
48 px; text contrast at least 4.5:1 for body text.
