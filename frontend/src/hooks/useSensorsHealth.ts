import { useCallback, useEffect, useState } from 'react'
import { getSensorsHealth } from '../api/client'
import type { ModalityStatus } from '../api/types'

export interface UseSensorsHealthResult {
  data: ModalityStatus[]
  loading: boolean
  error: string | null
  refetch: () => Promise<ModalityStatus[] | null>
}

export function useSensorsHealth(enabled = true): UseSensorsHealthResult {
  const [data, setData] = useState<ModalityStatus[]>([])
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const refetch = useCallback(async (): Promise<ModalityStatus[] | null> => {
    setLoading(true)
    try {
      const res = await getSensorsHealth()
      const safe = Array.isArray(res) ? res : []
      setData(safe)
      setError(null)
      return safe
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch sensor health')
      return null
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    getSensorsHealth()
      .then((res) => {
        if (cancelled) return
        setData(Array.isArray(res) ? res : [])
        setError(null)
      })
      .catch((err) => {
        if (cancelled) return
        setError(err instanceof Error ? err.message : 'Failed to fetch sensor health')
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
