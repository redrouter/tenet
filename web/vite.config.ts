/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, /api is proxied to the Tenet app server. Set TENET_API_URL
// to wherever `tenet` serves its API; in production the server serves dist/.
const api = process.env.TENET_API_URL;

export default defineConfig({
  plugins: [react()],
  server: api ? { proxy: { "/api": { target: api, changeOrigin: true } } } : {},
  build: { outDir: "dist", emptyOutDir: true },
  test: { environment: "node", include: ["src/**/*.test.ts", "src/**/*.test.tsx"] },
});
