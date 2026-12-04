import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'

describe('App', () => {
  afterEach(() => {
    cleanup()
    vi.unstubAllEnvs()
    vi.restoreAllMocks()
  })

  it('renders TARANG title, tagline, and 4 navigation routes', async () => {
    vi.stubEnv('VITE_USE_FIXTURES', '1')
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline in unit test'))

    render(<App />)

    expect(screen.getByRole('heading', { name: 'TARANG' })).toBeTruthy()
    expect(
      screen.getByText('When Sensors Fail, Intelligence Continues.'),
    ).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Command Center' })).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Signals & Fusion' })).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Failure Lab' })).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Research Bench' })).toBeTruthy()

    await waitFor(() => {
      expect(screen.getByText('SYNTHETIC_DEV FIXTURE')).toBeTruthy()
    })
  })
})
