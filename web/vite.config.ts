import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// `just web-dev` runs on the host network, so the stack's proxy is on localhost:8080.
const apiTarget = process.env["ROGUE_API_PROXY"] ?? "http://localhost:8080";

export default defineConfig({
  plugins: [react()],
  build: {
    // CSP: font-src and img-src have no data: for fonts, so no asset may be inlined.
    assetsInlineLimit: 0,
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: apiTarget,
        // The proxy's Host allow-list and the api's Origin check expect the stack's own origin.
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on("proxyReq", (proxyReq) => {
            if (proxyReq.getHeader("origin") !== undefined) proxyReq.setHeader("origin", apiTarget);
          });
        },
      },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    css: false,
  },
});
