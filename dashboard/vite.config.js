import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import viteCompression from 'vite-plugin-compression'
import { fileURLToPath, URL } from 'node:url'

const compressibleAsset = (file) => (
  !file.includes('/data/')
  && !file.includes('\\data\\')
  && /\.(js|mjs|css|html|json|svg|txt|xml)$/i.test(file)
)

// https://vite.dev/config/
export default defineConfig({
  publicDir: process.env.DASHBOARD_SKIP_PUBLIC_DATA === '1' ? false : 'public',
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    proxy: {
      '/api': {
        target: process.env.VITE_FINAL_TWIN_API_BASE_URL || 'http://127.0.0.1:5178',
        changeOrigin: true,
        secure: false,
      },
    },
  },
  preview: {
    host: '0.0.0.0',
    allowedHosts: ['geas.live', 'www.geas.live', '165.22.23.233'],
  },
  plugins: [
    react(),
    // Gzip compression for all built assets (JS, CSS, JSON, etc.)
    viteCompression({
      algorithm: 'gzip',
      ext: '.gz',
      threshold: 1024,           // Only compress files > 1KB
      deleteOriginFile: false,   // Keep originals as fallback
      filter: compressibleAsset,
    }),
    // Brotli compression — smaller than gzip, supported by all modern browsers
    viteCompression({
      algorithm: 'brotliCompress',
      ext: '.br',
      threshold: 1024,
      deleteOriginFile: false,
      filter: compressibleAsset,
    }),
  ],
  build: {
    // Enable minification for smaller bundles
    minify: 'esbuild',
    // Split vendor chunks for better caching
    rollupOptions: {
      output: {
        manualChunks: {
          // Separate large vendor libs into their own chunks
          'vendor-react': ['react', 'react-dom'],
          'vendor-map': ['leaflet', 'react-leaflet'],
          'vendor-charts': ['recharts'],
        },
      },
    },
    // Compress assets that are above 1KB
    assetsInlineLimit: 1024,
  },
})
