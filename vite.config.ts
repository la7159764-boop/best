import { cpSync } from 'node:fs'
import { join, relative, resolve, sep } from 'node:path'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

export default defineConfig({
  build: { copyPublicDir: false },
  plugins: [vue(), {
    name: 'campus-public-assets',
    apply: 'build',
    writeBundle(options) {
      if (!options.dir) return
      // Keep the original Blender study meshes in source control. Capacitor
      // bundles need only the new cast and the roster's WebP thumbnails.
      const source = resolve('public')
      cpSync(source, options.dir, {
        recursive: true,
        filter(file) {
          const path = relative(source, file)
          return path !== join('models','white-person.glb') &&
            path !== join('models','rodin-studio.glb') &&
            !(path.startsWith('portraits'+sep) && path.endsWith('.glb'))
        },
      })
    },
  }],
  server: {
    watch: {
      ignored: ['**/.venv/**', '**/backend/**', '**/android/**', '**/dist/**'],
    },
  },
})
