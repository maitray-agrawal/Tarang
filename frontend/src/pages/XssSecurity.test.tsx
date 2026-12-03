import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it } from 'vitest'
import { AppRoutes } from '../App'
import { TarangProvider } from '../context/TarangContext'
import { buildSyntheticScenario } from '../fixtures/syntheticDev'

describe('Frontend XSS, Storage Hygiene, and Inert Rendering', () => {
  afterEach(() => {
    cleanup()
    window.localStorage.clear()
    window.sessionStorage.clear()
  })

  it('keeps malicious XSS payloads inert across event messages, labels, run names, machine info, and abstain_reason', () => {
    const base = buildSyntheticScenario('abstained')
    const xssMsg = '<script>window.__xss=1</script><img src=x onerror="alert(1)">'
    const xssTool = '<svg onload="alert(2)">tool</svg>'
    const xssMachineId = '"><script>alert(3)</script>'
    const xssRunId = '<img src=x onerror=alert(4)>'
    const xssLabel = 'javascript:alert(5)//<script>bad</script>'
    const xssReason = '<iframe src="javascript:alert(6)"></iframe>blocked'
    const xssModel = '<b>tarang-test</b>'

    const poisonedFrame = {
      ...base.frame,
      run_id: xssRunId,
      machine: {
        ...base.frame.machine,
        id: xssMachineId,
        tool: xssTool,
      },
      trust: {
        ...base.frame.trust,
        abstained: true,
        abstain_reason: xssReason,
        model_version: xssModel,
      },
      events: [
        {
          ...base.frame.events[0],
          message: xssMsg,
        },
      ],
    }

    const { container } = render(
      <TarangProvider
        initialFrame={poisonedFrame}
        initialHistory={[poisonedFrame]}
        initialRecovery={base.recovery}
        initialMode="ws_connected"
        initialRuns={[
          {
            run_id: xssRunId,
            label: xssLabel,
            window_count: 50,
          },
        ]}
        disableNetworkEffects
      >
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    // No executable DOM elements injected by any payload
    expect(container.querySelectorAll('script').length).toBe(0)
    expect(container.querySelectorAll('iframe').length).toBe(0)
    expect(container.querySelectorAll('img').length).toBe(0)
    expect(container.querySelectorAll('[onerror], [onload]').length).toBe(0)

    // Inert plain text rendered safely without script execution
    expect(screen.getAllByText(xssMsg).length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText(xssTool).length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText(xssReason).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByRole('option', { name: xssLabel })).toBeTruthy()
    expect(container.innerHTML).not.toContain('<iframe>')
    expect(container.innerHTML).not.toContain('<img src=x')

    // Trust Drawer inspection also escapes every field safely
    const dialogTrigger = screen.getAllByRole('button', { name: /Inspect Envelope/i })[0]
    dialogTrigger.click()
    const htmlSnapshot = within(container).getByTestId('live-status-sentence').innerHTML
    expect(htmlSnapshot).not.toContain('<script>')

    // Zero secrets or tokens leaked into localStorage or sessionStorage
    expect(window.localStorage.length).toBe(0)
    expect(window.sessionStorage.length).toBe(0)
  })
})
