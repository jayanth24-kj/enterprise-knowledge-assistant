import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.js"],
    include: ["src/**/*.{test,spec}.{js,jsx}"],
    restoreMocks: true,
    clearMocks: true,
    env: {
      VITE_API_BASE_URL: "http://127.0.0.1:8000",
      VITE_ENTRA_TENANT_ID: "test-tenant-id",
      VITE_ENTRA_CLIENT_ID: "test-frontend-client-id",
      VITE_ENTRA_API_CLIENT_ID: "test-api-client-id",
      VITE_ENTRA_REDIRECT_URI: "http://localhost:5173"
    }
  }
});
