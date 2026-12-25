import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: { proxy: { '/api': 'http://127.0.0.1:4396' } },
  build: { target: 'es2022', rollupOptions: {output: { manualChunks: { vue: ['vue'] } }} }
})
