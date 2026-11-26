# web/: analyst UI

React 19, Vite, strict TypeScript, TanStack Query, React Router, `openapi-fetch`. Design: [docs/design/DESIGN.md](../docs/design/DESIGN.md), [PRODUCT.md](../docs/design/PRODUCT.md), [architecture.md](../docs/design/architecture.md) sections 6, 8, 9 and 12.

## Node runs in a container only

The host has no Node and must not get one. Every `npm`/`node` command goes through [scripts/node.sh](scripts/node.sh), which runs `node:22.23.4-bookworm-slim` as your uid with `web/` mounted at `/web` and the npm cache in `~/.cache/rogue-web-npm`. Use the `just` recipes from the repo root:

| Recipe             | What it does                                                                                           |
| ------------------ | ------------------------------------------------------------------------------------------------------ |
| `just web-install` | `npm ci` into `web/node_modules` (a no-op while current)                                               |
| `just web-gen`     | regenerate `src/api/schema.d.ts` from `openapi.json`                                                   |
| `just web-dev`     | Vite on http://127.0.0.1:5173, `/api` proxied to the stack on `localhost:8080` (`just stack-up` first) |
| `just web-build`   | production build into `web/dist`                                                                       |
| `just web-lint`    | `tsc --noEmit`, ESLint, `prettier --check`                                                             |
| `just web-format`  | `prettier --write`                                                                                     |
| `just web-test`    | Vitest (jsdom, msw, jest-axe)                                                                          |
| `just web-e2e`     | Playwright smoke test against the running stack, in the Playwright image                               |

`just lint` and `just test` cover the Python code only; run `just web-lint` and `just web-test` for `web/`. They need a Docker daemon and fail without one. To add a dependency: `web/scripts/node.sh npm install <pkg>` and commit `package-lock.json`.

The `rogue-web` image (`deploy/proxy/Dockerfile`) builds the SPA in its own Node stage and serves `dist/` from Caddy; `just stack-up` rebuilds it.

## API client

`openapi.json` is written by the api (`just api-schema`) and is the contract. `just web-gen` turns it into `src/api/schema.d.ts`; [src/api/client.ts](src/api/client.ts) wraps it. Every unsafe call carries `Content-Type: application/json` and the `X-CSRF-Token`, which lives in a module variable only (never storage, URL or DOM). A reload gets a new token from `GET /api/v1/auth/session`. Any 401 other than login or session probing signs the UI out.

## Adding a screen

1. Add the route in [src/App.tsx](src/App.tsx) under `RequireSession`, replacing the `Placeholder`.
2. Fetch with `useQuery` and `api.GET(...)`; render command text and hostnames as React text nodes only. ESLint bans `dangerouslySetInnerHTML`, `innerHTML` and friends.
3. Use the tokens in [src/styles/tokens.css](src/styles/tokens.css) (CSS custom properties from DESIGN.md); do not hard-code colors.
4. Test with `renderApp(path)` from [src/test/render.tsx](src/test/render.tsx) and msw handlers (`server.use(...)`); run `axe` on new screens.

## CSP

The proxy's CSP allows one inline script, the theme script in [index.html](index.html), by SHA-256. If you edit it, update the hash in [deploy/Caddyfile](../deploy/Caddyfile); `tests/server/test_compose.py` fails until they match. `index.html` is excluded from Prettier so the bytes stay fixed.
