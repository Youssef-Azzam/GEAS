import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import viteCompression from 'vite-plugin-compression'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    // Gzip compression for all built assets (JS, CSS, JSON, etc.)
    viteCompression({
      algorithm: 'gzip',
      ext: '.gz',
      threshold: 1024,           // Only compress files > 1KB
      deleteOriginFile: false,   // Keep originals as fallback
    }),
    // Brotli compression — smaller than gzip, supported by all modern browsers
    viteCompression({
      algorithm: 'brotliCompress',
      ext: '.br',
      threshold: 1024,
      deleteOriginFile: false,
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
