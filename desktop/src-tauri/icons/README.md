# App icons — Terra hibiscus brand mark

This directory holds the macOS app icon set referenced by `tauri.conf.json`
(`bundle.icon`). The set is **committed** and `cargo tauri build` uses it as-is.

The brand mark is a **hibiscus** (looping stems passing flowers along = clean
agent-to-agent memory handoff): five pink petals, a golden stamen, and a leaf
stem on a warm cream squircle, in the product palette (accent `#b5476b`).

## Files

| File | Size(s) | Used by |
|---|---|---|
| `icon.png` | 1024² | **master** — regenerate everything from this |
| `32x32.png` | 32² | small UI / bundler |
| `128x128.png` | 128² | bundler |
| `128x128@2x.png` | 256² | retina |
| `icon.icns` | 16²–1024² (multi-res) | macOS `.app` bundle |
| `icon.ico` | 16²–256² (multi-res) | Windows ref in config |

## Regenerating

The master (`icon.png`) was drawn procedurally with Pillow. To regenerate the
derived sizes from the master, use the Tauri CLI:

```sh
# from desktop/src-tauri
cargo tauri icon icons/icon.png
```

That rewrites the full set (PNGs, `.icns`, `.ico`). To restyle the mark itself,
replace `icon.png` with a new ≥1024×1024 master (transparent or full-bleed
square) and re-run the command above.
