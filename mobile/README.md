# Propagon for iPhone and Android

The Propagon simulator as a phone app, one code base for both. The whole Python package runs on the
phone (Pyodide and NumPy in a background worker), so it works without internet and gives the same
numbers as on a computer.

- **Map:** a city in 3D. Place an antenna and receivers, trace the signal paths or map the coverage. Two
  maps are built in; others are downloaded from OpenStreetMap around you or around coordinates.
- **Lab:** eight experiments that need no map (path loss, fading, beams, smart surfaces, satellites,
  air and rain, sensing, MIMO).
- **Runs:** the last 30 runs, kept on the phone. Share the results as a zip; its `setup.toml` runs
  unchanged with `propagon run setup.toml`.

## Files

| | |
|---|---|
| `src/` | the interface: HTML, CSS and JavaScript, no framework |
| `src/py/mobile_api.py` | the Python functions the interface calls |
| `scripts/build-web.mjs` | puts interface, Python and the `propagon/` package of this repository into `www/` |
| `android/`, `ios/` | the native projects (Capacitor 8) |
| `tests/` | see below |

`src/map.js` draws the city with plain WebGL. `src/app.css` holds two looks, `html.ios` and
`html.android` (Material 3); both follow the phone's light or dark mode. The build computes the
built-in maps and the Lab previews (`scripts/first.py`), so the first screen does not wait for Python.

## Build

Needs Node 22 and Python 3 with NumPy. Android also needs JDK 21 and the Android SDK (or Android
Studio); iPhone needs a Mac with Xcode 26.

```bash
cd mobile
npm ci
npm run sync                          # after every change in src/ or propagon/
cd android && ./gradlew assembleDebug # app/build/outputs/apk/debug/app-debug.apk
npx cap open ios                      # then press Run in Xcode
```

In the browser: `npm run build && npx serve www`. `node scripts/build-web.mjs --cdn DIR` writes the version
for a website, which can be added to the home screen and works offline after the first visit.

## Test

`npm test` checks the Python functions, then drives the app in three phone-sized browsers and compares
every model and experiment with normal Python (needs Playwright). The `mobile` workflow also
runs the real apps on an Android emulator and an iPhone simulator with `tests/selftest.js` inside.

## Install without a store

- **Android:** open `propagon.apk` on the phone and allow installing from this source.
- **iPhone:** connect it to a Mac, open the project in Xcode, choose your Apple ID under Signing &
  Capabilities, and press Run. With a free Apple ID the app works for 7 days, then press Run again.

## Stores

Google Play needs a signed bundle: set `PROPAGON_KEYSTORE`, `PROPAGON_KEYSTORE_PASSWORD`,
`PROPAGON_KEY_ALIAS` and `PROPAGON_KEY_PASSWORD`, then `./gradlew bundleRelease`. The App Store needs
an Apple Developer membership: Product > Archive in Xcode. Keep keys out of the repository.

Powered by JuliaSpace LLC. Apache 2.0.
