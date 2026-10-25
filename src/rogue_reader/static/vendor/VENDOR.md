# Vendored scripts

Pinned builds served from this directory, never fetched from a CDN at run time. The reader loads the virtualizer as an
ES module and the Provenance page loads the Vega builds as classic scripts.

| File | Package | Version | Source | sha256 |
|---|---|---|---|---|
| `virtual-core-3.13.12.js` | `@tanstack/virtual-core` (MIT) | 3.13.12 | https://cdn.jsdelivr.net/npm/@tanstack/virtual-core@3.13.12/+esm | `f02c3cb30ccad24e082d1aa43737dd27e9a2daa9bf759f4a2d932a3b5d6cb8c3` |
| `vega-6.4.0.min.js` | `vega` (BSD-3-Clause) | 6.4.0 | https://cdn.jsdelivr.net/npm/vega@6.4.0/build/vega.min.js | `8f6a3587cf8d4f42c7e08120e3eb05d067e746d554e39d2dcf52acc0bd5ba28f` |
| `vega-lite-6.4.1.min.js` | `vega-lite` (BSD-3-Clause) | 6.4.1 | https://cdn.jsdelivr.net/npm/vega-lite@6.4.1/build/vega-lite.min.js | `6d5035fdd429b4bc6f91f3754426c3f516f3dbd8e08b105cfc2496bed4ebd254` |
| `vega-embed-7.3.0.min.js` | `vega-embed` (BSD-3-Clause) | 7.3.0 | https://cdn.jsdelivr.net/npm/vega-embed@7.3.0/build/vega-embed.min.js | `b1455caba2fb1a72fb46025ba0ba1316e2dbc7f0dd40a3f6040172bf9c08ba91` |

Why the jsDelivr `+esm` build: the package's own `dist/esm/index.js` imports `./utils.js` and reads
`process.env.NODE_ENV`, so in a browser it needs two files and a `process` shim. The `+esm` build is the same module
bundled into one file with `NODE_ENV` resolved. jsDelivr builds `+esm` on request, so fetching the URL again may not
reproduce the bytes (the file's header says so); the hash pins the committed copy.

Why the IIFE builds: the packages' ES module builds import `vega`, `vega-lite` and d3 packages by bare specifier and
would need an import map; the `.min.js` builds are self-contained and define `window.vega`, `window.vegaLite` and
`window.vegaEmbed`. They are the packages' static build files, so `curl` of the URL above reproduces the bytes.
Versions: vega-lite 6.4.1 is the schema altair 6.3.0 emits (`altair.SCHEMA_VERSION`); vega 6.4.0 satisfies its
`vega ^6.0.0` peer dependency; vega-embed 7.3.0 bundles vega-tooltip.
