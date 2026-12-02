import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ModalityStatus } from '../../api/types'
import { SensorHealthList } from './SensorHealthList'

const SAMPLE_MODALITIES: ModalityStatus[] = [
  {
    modality: 'vibration',
    availability: 'missing',
    reliability: 0.0,
    failure_type: 'dropout',
    recovery_phase: 'failed',
    provenance: 'inferred',
    weight: 0.08,
  },
  {
    modality: 'acoustic',
    availability: 'degraded',
    reliability: 0.62,
    failure_type: 'noise',
    recovery_phase: 'restoring',
    provenance: 'observed',
    weight: 0.54,
  },
  {
    modality: 'power',
    availability: 'observed',
    reliability: 0.96,
    failure_type: 'none',
    recovery_phase: 'healthy',
    provenance: 'observed',
    weight: 0.38,
  },
  {
    modality: 'mtconnect',
    availability: 'observed',
    reliability: 1.0,
    failure_type: 'none',
    recovery_phase: 'healthy',
    provenance: 'observed',
    weight: 0.0,
  },
]

describe('SensorHealthList', () => {
  afterEach(() => {
    cleanup()
  })

  it('renders physical vs MTConnect Context rows, Observed vs Ghost Inferred, and Reconnect trigger', () => {
    const onReconnect = vi.fn()
    render(<SensorHealthList modalities={SAMPLE_MODALITIES} onReconnect={onReconnect} />)

    expect(
      screen.getByText(/Replay physical telemetry channel validation & fault diagnostics/i),
    ).toBeTruthy()
    expect(screen.queryByText(/Live physical telemetry/i)).toBeNull()

    expect(screen.getByText('Vibration (Triaxial Piezo)')).toBeTruthy()
    expect(screen.getByText('MTConnect (Context — Telemetry only)')).toBeTruthy()
    expect(screen.getByText('Context Only')).toBeTruthy()
    expect(screen.getByText('Ghost Inferred')).toBeTruthy()
    expect(screen.getAllByText('Observed').length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByText('RECOVERING').length).toBeGreaterThanOrEqual(2)
    expect(screen.getByText('0.00')).toBeTruthy()
    expect(screen.getByText('0.62')).toBeTruthy()
    expect(screen.getByText('0.96')).toBeTruthy()
    expect(screen.getAllByText('Sensor health').length).toBe(3)
    expect(screen.queryByText('Reliability')).toBeNull()
    const tooltips = screen.getAllByLabelText('Sensor health tooltip')
    expect(tooltips.length).toBe(3)
    expect(tooltips[0].getAttribute('title')).toMatch(/Signal DNA fault detector/i)
    expect(tooltips[0].getAttribute('title')).toMatch(/not the probability/i)

    fireEvent.click(screen.getByRole('button', { name: 'Reconnect' }))
    expect(onReconnect).toHaveBeenCalledWith('vibration')
  })

  it('renders loading, empty, error, healthy, degraded, failed, recovering, and abstained variants', () => {
    const { rerender, container } = render(
      <SensorHealthList modalities={[]} variant="loading" />,
    )
    expect(container.querySelector('[data-variant="loading"]')).toBeTruthy()

    rerender(<SensorHealthList modalities={[]} variant="empty" />)
    expect(screen.getByText(/No sensor channel telemetry available/i)).toBeTruthy()

    rerender(
      <SensorHealthList
        modalities={[]}
        variant="error"
        errorMessage="Sensor health endpoint returned 500"
      />,
    )
    expect(screen.getByText('Sensor health endpoint returned 500')).toBeTruthy()

    for (const v of ['healthy', 'degraded', 'failed', 'recovering', 'abstained'] as const) {
      rerender(<SensorHealthList modalities={SAMPLE_MODALITIES} variant={v} />)
      expect(container.querySelector(`[data-variant="${v}"]`)).toBeTruthy()
    }
  })
})
