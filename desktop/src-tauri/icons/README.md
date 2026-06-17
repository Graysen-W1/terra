# App icons

This directory holds the macOS app icon set referenced by `tauri.conf.json`
(`bundle.icon`). Binary icon assets are **not** checked in here yet.

The Terra brand mark is a **hibiscus** (looping stems passing flowers along =
clean agent-to-agent memory handoff). Drop a single square master PNG
(≥ 1024×1024, transparent background) named `icon.png` into this folder, then
generate the full set with the Tauri CLI:

```sh
# from desktop/src-tauri (or pass the path explicitly)
cargo tauri icon icons/icon.png
```

That produces every file the bundler expects:

- `32x32.png`, `128x128.png`, `128x128@2x.png`
- `icon.icns` (macOS)
- `icon.ico` (Windows — unused by the macOS bundle but referenced by config)

The generated binaries are build artifacts; commit them once the final hibiscus
master is approved, or generate them in CI before `cargo tauri build`.
