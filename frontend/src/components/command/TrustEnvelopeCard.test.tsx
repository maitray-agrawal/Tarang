import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { TrustEnvelope } from '../../api/types'
import { SourceBadge } from '../SourceBadge'
import { TrustEnvelopeCard } from './TrustEnvelopeCard'

const BASE_TRUST: TrustEnvelope = {
  state: 'normal',
  probs: { normal: 0.942, abnormal: 0.041, defective_tool: 0.017 },
  confidence: 0.942,
  uncertainty: 0.07,
  abstained: false,
  abstain_reason: null,
  observed_count: 3,
  inferred_count: 0,
  model_version: 'tarang-0.1.0',
  data_origin: 'replay',
}

describe('TrustEnvelopeCard', () => {
  afterEach(() => {
    cleanup()
  })

  it('renders healthy variant with separate confidence and uncertainty tooltips', () => {
    const onInspect = vi.fn()
    render(<TrustEnvelopeCard trust={BASE_TRUST} onInspect={onInspect} variant="healthy" />)

    expect(screen.getByText('Normal Cutting')).toBeTruthy()
    expect(screen.getByText('94.2%')).toBeTruthy()
    expect(screen.getByText('0.07')).toBeTruthy()
    expect(screen.getByLabelText('Calibrated Confidence tooltip')).toBeTruthy()
    expect(screen.getByLabelText('Ensemble Uncertainty tooltip')).toBeTruthy()
    expect(screen.getByText(/3 Observed/)).toBeTruthy()
    expect(screen.getByText(/0 Inferred/)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /Inspect Envelope/i }))
    expect(onInspect).toHaveBeenCalledTimes(1)
  })

  it('renders inferred variant with Ghost Channel marker and degraded styling', () => {
    const inferredTrust: TrustEnvelope = {
      ...BASE_TRUST,
      confidence: 0.836,
      uncertainty: 0.24,
      observed_count: 2,
      inferred_count: 1,
    }
    const { container } = render(
      <TrustEnvelopeCard trust={inferredTrust} onInspect={vi.fn()} />,
    )

    expect(screen.getByText(/2 Observed/)).toBeTruthy()
    expect(screen.getByText(/1 Inferred \(Ghost Channel\)/)).toBeTruthy()
    expect(container.querySelector('[data-variant="degraded"]')).toBeTruthy()
  })

  it('renders abstained variant with explicit ABSTAINED state and abstain_reason', () => {
    const abstainedTrust: TrustEnvelope = {
      ...BASE_TRUST,
      state: 'abnormal',
      confidence: 0.418,
      uncertainty: 0.79,
      abstained: true,
      abstain_reason: 'Confidence 41.8% < 65.0% and ensemble uncertainty 0.79 > 0.50 limit.',
      observed_count: 1,
      inferred_count: 2,
    }
    render(<TrustEnvelopeCard trust={abstainedTrust} onInspect={vi.fn()} variant="abstained" />)

    expect(screen.getAllByText('ABSTAINED').length).toBeGreaterThanOrEqual(2)
    expect(screen.getByText(/Abstention Status: ABSTAINED/)).toBeTruthy()
    expect(
      screen.getByText(/Confidence 41\.8% < 65\.0% and ensemble uncertainty 0\.79 > 0\.50 limit\./),
    ).toBeTruthy()
  })

  it('renders loading, empty, error, failed, and recovering variants cleanly', () => {
    const { rerender, container } = render(
      <TrustEnvelopeCard trust={null} onInspect={vi.fn()} variant="loading" />,
    )
    expect(container.querySelector('[data-variant="loading"]')).toBeTruthy()

    rerender(<TrustEnvelopeCard trust={null} onInspect={vi.fn()} variant="empty" />)
    expect(screen.getByText(/No calibrated prediction envelope emitted yet/i)).toBeTruthy()

    rerender(
      <TrustEnvelopeCard
        trust={null}
        onInspect={vi.fn()}
        variant="error"
        errorMessage="API 503 Unavailable"
      />,
    )
    expect(screen.getByText('API 503 Unavailable')).toBeTruthy()

    rerender(<TrustEnvelopeCard trust={BASE_TRUST} onInspect={vi.fn()} variant="recovering" />)
    expect(container.querySelector('[data-variant="recovering"]')).toBeTruthy()

    rerender(<TrustEnvelopeCard trust={BASE_TRUST} onInspect={vi.fn()} variant="failed" />)
    expect(container.querySelector('[data-variant="failed"]')).toBeTruthy()
  })

  it('renders red DEV DATA badge in SourceBadge when data_origin or synthetic_dev flag indicates synthetic data', () => {
    const { rerender } = render(<SourceBadge dataOrigin="synthetic_dev" />)
    let badge = screen.getByTestId('stream-origin-badge')
    expect(badge.textContent).toContain('DEV DATA')
    expect(badge.className).toContain('#D64545')

    rerender(<SourceBadge dataOrigin="replay" syntheticDev />)
    badge = screen.getByTestId('stream-origin-badge')
    expect(badge.textContent).toContain('DEV DATA')
    expect(badge.className).toContain('#D64545')

    rerender(<SourceBadge dataOrigin="replay" syntheticDev={false} />)
    badge = screen.getByTestId('stream-origin-badge')
    expect(badge.textContent).toContain('REPLAY')
    expect(badge.textContent).not.toContain('DEV DATA')
  })

  it('shows "Insufficient evidence: no calibrated model yet" and hides class predictions for availability-only frames', () => {
    const availabilityTrust: TrustEnvelope = {
      ...BASE_TRUST,
      state: 'abnormal',
      confidence: 0.42,
      uncertainty: 0.85,
      abstained: true,
      abstain_reason: 'No calibrated classification model promoted yet.',
      model_version: 'tarang-dataset-availability-only',
      probs: {
        normal: 0.34,
        abnormal: 0.33,
        defective_tool: 0.33,
      },
    }
    render(
      <TrustEnvelopeCard trust={availabilityTrust} onInspect={vi.fn()} variant="abstained" />,
    )

    expect(screen.getByText('Insufficient evidence: no calibrated model yet')).toBeTruthy()
    expect(screen.getByText('No calibrated model yet')).toBeTruthy()
    expect(screen.queryByText('Normal Cutting')).toBeNull()
    expect(screen.queryByText('Abnormal Behavior')).toBeNull()
    expect(screen.queryByText('Defective Tool')).toBeNull()
    expect(screen.queryByText('42.0%')).toBeNull()
  })
})
