import { useEffect, useRef, useState } from 'react'

/**
 * Throttles rapid updates to at most once every `intervalMs` (~4 fps at 250 ms)
 * while always rendering the initial value immediately.
 */
export function useThrottledValue<T>(value: T, intervalMs = 250): T {
  const [throttled, setThrottled] = useState<T>(value)
  const lastUpdatedRef = useRef<number>(0)
  const latestRef = useRef<T>(value)

  useEffect(() => {
    latestRef.current = value
    const now = Date.now()
    const elapsed = now - lastUpdatedRef.current
    if (elapsed >= intervalMs) {
      lastUpdatedRef.current = now
      const id = window.setTimeout(() => {
        setThrottled(latestRef.current)
      }, 0)
      return () => window.clearTimeout(id)
    }

    const wait = Math.max(16, intervalMs - elapsed)
    const timer = window.setTimeout(() => {
      lastUpdatedRef.current = Date.now()
      setThrottled(latestRef.current)
    }, wait)
    return () => window.clearTimeout(timer)
  }, [value, intervalMs])

  return throttled
}
