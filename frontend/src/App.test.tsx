import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import App from './App'

describe('App', () => {
  it('renders TARANG title and tagline', () => {
    render(<App />)
    expect(screen.getByRole('heading', { name: 'TARANG' })).toBeTruthy()
    expect(
      screen.getByText('When Sensors Fail, Intelligence Continues.'),
    ).toBeTruthy()
  })
})
