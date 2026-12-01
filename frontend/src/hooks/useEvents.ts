import { useCallback, useEffect, useState } from 'react'
import { getEvents } from '../api/client'
import type { SystemEvent } from '../api/types'

export interface UseEventsResult {
  data: SystemEvent[]
  loading: boolean
  error: string | null
  refetch: () => Promise<SystemEvent[] | null>
}

export function useEvents(limit = 50, enabled = true): UseEventsResult {
  const [data, setData] = useState<SystemEvent[]>([])
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const refetch = useCallback(async (): Promise<SystemEvent[] | null> => {
    setLoading(true)
    try {
      const res = await getEvents(limit)
      const safe = Array.isArray(res) ? res : []
      setData(safe)
      setError(null)
      return safe
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch replay events')
      return null
    } finally {
      setLoading(false)
    }
  }, [limit])

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    getEvents(limit)
      .then((res) => {
        if (cancelled) return
        setData(Array.isArray(res) ? res : [])
        setError(null)
      })
      .catch((err) => {
        if (cancelled) return
        setError(err instanceof Error ? err.message : 'Failed to fetch replay events')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [enabled, limit])

  return { data, loading, error, refetch }
}
