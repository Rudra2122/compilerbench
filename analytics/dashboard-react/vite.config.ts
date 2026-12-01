import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built into analytics/dashboard/dist and served by FastAPI (analytics/api/app.py).
// `npm run dev` proxies /api to a running `uvicorn analytics.api.app:app --port 8765`.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../dashboard/dist", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
  test: { environment: "node" },
});
