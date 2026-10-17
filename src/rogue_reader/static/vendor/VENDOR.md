# Vendored scripts

Pinned builds served from this directory, never fetched from a CDN at run time. The reader loads them as ES modules.

| File | Package | Version | Source | sha256 |
|---|---|---|---|---|
| `virtual-core-3.13.12.js` | `@tanstack/virtual-core` (MIT) | 3.13.12 | https://cdn.jsdelivr.net/npm/@tanstack/virtual-core@3.13.12/+esm | `f02c3cb30ccad24e082d1aa43737dd27e9a2daa9bf759f4a2d932a3b5d6cb8c3` |

Why the jsDelivr `+esm` build: the package's own `dist/esm/index.js` imports `./utils.js` and reads
`process.env.NODE_ENV`, so in a browser it needs two files and a `process` shim. The `+esm` build is the same module
bundled into one file with `NODE_ENV` resolved. Verify with `shasum -a 256 virtual-core-3.13.12.js`. The hash pins
the committed file as jsDelivr generated it with Rollup 4.62.2 and esbuild 0.28.1 on 2026-10-17; the URL is
dynamically generated, so fetching it again may not reproduce the bytes (the file's own header says not to use SRI).

What the reader uses: `Virtualizer` with `observeElementRect`, `observeElementOffset` and `elementScroll`, dynamic row
heights through `measureElement` (an expanded command or the mark form grows its row), and `scrollToIndex` for keyboard
focus. Checked on the longest run in the tables (terminalbench2_trajectories, 1,148 steps): the list holds about 40 row
elements at any scroll position.
