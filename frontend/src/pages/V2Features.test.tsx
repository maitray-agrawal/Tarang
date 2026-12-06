import { cleanup, render, screen } from '@testing-library/react'
import axe from 'axe-core'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it } from 'vitest'
import { AppRoutes } from '../App'
import { ModalityStatusStrip } from '../components/command/ModalityStatusStrip'
import { RevealScoreboardCard } from '../components/command/RevealScoreboardCard'
import { SignalChart } from '../components/command/SignalChart'
import { TarangProvider } from '../context/TarangContext'
import { buildSyntheticScenario } from '../fixtures/syntheticDev'

describe('TARANG-V2 404 Route, Inferred Conformal Bands, Strip, Reveal & A11y', () => {
  afterEach(() => {
    cleanup()
  })

  it('renders designed 404 NotFound page with TARANG brand, valid routes, document.title, and zero axe violations', async () => {
    const base = buildSyntheticScenario('normal')
    const { container } = render(
      <TarangProvider
        initialFrame={base.frame}
        initialHistory={base.history}
        initialMode="ws_connected"
        disableNetworkEffects
      >
        <MemoryRouter initialEntries={['/does-not-exist']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    expect(screen.getByTestId('not-found-page')).toBeTruthy()
    expect(screen.getByText(/404 — Page Not Found/i)).toBeTruthy()
    expect(screen.getByRole('link', { name: /Back to Command Center/i })).toBeTruthy()
    expect(document.title).toContain('404')

    const results = await axe.run(container)
    const seriousOrCritical = results.violations.filter(
      (v) => v.impact === 'serious' || v.impact === 'critical',
    )
    expect(seriousOrCritical).toHaveLength(0)
  })

  it('renders INFERRED dashed line + 90% band, OBSERVED badges, ModalityStatusStrip, and RevealScoreboardCard', async () => {
    const failed = buildSyntheticScenario('failed')
    const inferredModalities = failed.frame.modalities.map((m) =>
      m.modality === 'acoustic'
        ? { ...m, provenance: 'inferred' as const, recovery_phase: 'failed' as const }
        : m,
    )
    const ghostV2 = {
      modality: 'acoustic' as const,
      inferred: true,
      observed: false,
      uncertainty: 0.42,
      method: 'history_hold_conformal',
      gap_length: 3,
      summary_metric_name: 'aco_s0_rms',
      summary_value: 0.0421,
      summary_low: 0.0112,
      summary_high: 0.0730,
    }

    const { container } = render(
      <div className="space-y-4">
        <ModalityStatusStrip modalities={inferredModalities} ghost={ghostV2} />
        <SignalChart
          signals={failed.frame.signals}
          modalities={inferredModalities}
          ghost={ghostV2}
          abstained={false}
        />
        <RevealScoreboardCard
          reveals={[
            {
              modality: 'acoustic',
              window_id: 'imi_vm20i_dataset3__w00010',
              method: 'history_hold_conformal',
              gap_length: 3,
              primary_feature: 'aco_s0_rms',
              estimated_value: 0.0421,
              observed_value: 0.0448,
              interval_low: 0.0112,
              interval_high: 0.073,
              primary_abs_error: 0.0027,
              primary_inside_band: true,
              nrmse: 0.412,
              mae: 0.009,
              interval_hit_rate: 0.91,
              observed_at: '2026-12-06T12:00:00Z',
            },
            {
              modality: 'vibration',
              window_id: 'imi_vm20i_dataset3__w00012',
              method: 'history_hold_conformal',
              gap_length: 2,
              primary_feature: 'vib_acc0_rms',
              estimated_value: 0.118,
              observed_value: 0.125,
              interval_low: 0.08,
              interval_high: 0.16,
              primary_abs_error: 0.007,
              primary_inside_band: true,
              nrmse: 0.35,
              mae: 0.008,
              interval_hit_rate: 0.88,
              observed_at: '2026-12-06T12:00:04Z',
            },
          ]}
        />
      </div>,
    )

    expect(screen.getByTestId('modality-status-strip').textContent).toContain('Inferred')
    expect(screen.getByTestId('modality-status-strip').textContent).toContain('Observed')
    expect(screen.getAllByText(/INFERRED · 90% BAND/i).length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText(/aco_s0_rms/i).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByTestId('latest-reveal-summary').textContent).toContain('We estimated')
    expect(screen.getByTestId('latest-reveal-summary').textContent).toContain('Inside 90% band: Yes')
    const scrollRegion = screen.getByRole('region', { name: 'Session reveal scoreboard table' })
    expect(scrollRegion.getAttribute('tabindex')).toBe('0')

    const results = await axe.run(container)
    const seriousOrCritical = results.violations.filter(
      (v) => v.impact === 'serious' || v.impact === 'critical',
    )
    expect(seriousOrCritical).toHaveLength(0)
  })
})
