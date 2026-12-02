import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import type { Plugin } from 'vite'
import { defineConfig } from 'vitest/config'

function forbidDevFixturesInProd(): Plugin {
  return {
    name: 'forbid-dev-fixtures-in-prod',
    apply: 'build',
    moduleParsed(info) {
      if (process.env.VITE_USE_FIXTURES === '1') return
      const normalized = info.id.replace(/\\/g, '/')
      if (normalized.includes('/src/dev/') || normalized.includes('/src/fixtures/')) {
        this.error(`Production build must not import dev fixtures module: ${info.id}`)
      }
    },
    generateBundle(_options, bundle) {
      if (process.env.VITE_USE_FIXTURES === '1') return
      for (const item of Object.values(bundle)) {
        if (item.type !== 'chunk') continue
        for (const modId of Object.keys(item.modules)) {
          const normalized = modId.replace(/\\/g, '/')
          if (normalized.includes('/src/dev/') || normalized.includes('/src/fixtures/')) {
            this.error(
              `Production build chunk ${item.fileName} contains dev fixture module ${modId}`,
            )
          }
        }
      }
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss(), forbidDevFixturesInProd()],
  test: {
    environment: 'jsdom',
    globals: true,
  },
})
