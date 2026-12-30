import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The dev and preview servers proxy to FastAPI, so no CORS change is needed in the backend.
const proxy = { '/api': 'http://127.0.0.1:8000', '/health': 'http://127.0.0.1:8000' };

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
});
