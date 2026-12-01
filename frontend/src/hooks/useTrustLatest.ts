import { useCallback, useEffect, useState } from 'react'
import { getTrustLatest } from '../api/client'
import type { TrustEnvelope } from '../api/types'

export interface UseTrustLatestResult {
  data: TrustEnvelope | null
  loading: boolean
  error: string | null
  refetch: () => Promise<TrustEnvelope | null>
}

export function useTrustLatest(enabled = true): UseTrustLatestResult {
  const [data, setData] = useState<TrustEnvelope | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const refetch = useCallback(async (): Promise<TrustEnvelope | null> => {
    setLoading(true)
    try {
      const res = await getTrustLatest()
      setData(res)
      setError(null)
      return res
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch latest TrustEnvelope')
      return null
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    getTrustLatest()
      .then((res) => {
        if (cancelled) return
        setData(res)
        setError(null)
      })
      .catch((err) => {
        if (cancelled) return
        setError(
          err instanceof Error ? err.message : 'Failed to fetch latest TrustEnvelope',
        )
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [enabled])

  return { data, loading, error, refetch }
}
