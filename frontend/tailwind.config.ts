import type { Config } from 'tailwindcss'

const config: Config = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        midnight: '#0B2A33',
        teal: {
          DEFAULT: '#0E7C7B',
          dark: '#0A5C5B',
        },
        mint: '#D7F2EA',
        warning: '#F5921E',
        danger: '#D64545',
        page: '#F6F7F8',
        surface: '#F8FAFC',
        card: '#FFFFFF',
        border: '#E6E9EC',
        ink: '#0F1B22',
        muted: '#5B6B75',
        vibration: '#0E7C7B',
        acoustic: '#F5921E',
        current: '#1F6FEB',
        mtconnect: '#7A8791',
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      borderRadius: {
        card: '12px',
        control: '8px',
      },
      boxShadow: {
        card: '0 1px 8px rgba(0, 0, 0, 0.04)',
      },
    },
  },
  plugins: [],
}

export default config
