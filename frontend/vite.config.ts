import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/zrender/')) return 'charts-renderer'
          if (id.includes('/node_modules/echarts/')) return 'charts'
          if (id.includes('/node_modules/katex/')) return 'formula'
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': process.env.HIT_DEV_API_URL ?? 'http://127.0.0.1:8000',
    },
  },
})
