import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../web_api/static',
    emptyOutDir: true,
    target: 'es2022',
  },
})
