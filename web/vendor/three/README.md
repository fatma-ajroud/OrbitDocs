# Vendored three.js

- Source: the `three@0.187.0` package from npm (MIT, see `LICENSE`).
- Files: `three.module.js` and `three.core.js` from `build/`, and `RoomEnvironment.js` from `examples/jsm/environments/`.
- Each file was minified on its own with `esbuild --minify --format=esm --legal-comments=none`. They are not bundled or otherwise modified.
- One edit: in `RoomEnvironment.js` the import `from"three"` was rewritten to `from"./three.module.js"`, so the page needs no import map.

To update: install the new version from npm, repeat the steps above, and replace these three files and `LICENSE`.
