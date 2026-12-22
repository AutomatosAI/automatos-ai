'use client'

/**
 * PRD-300, the "Tell Auto" bar (A4) — the tiles attached to the next sentence, and whether the bar's "Attach a tile"
 * is waiting for a click on one. Several may be attached, each once, in the order they were attached.
 */
import { useCallback, useState } from 'react'

export interface Attached {
  readonly ids: readonly string[]
  /** "Attach a tile" was pressed: the next tile clicked is attached. */
  readonly picking: boolean
  readonly attach: (id: string) => void
  readonly detach: (id: string) => void
  /** Detaches the last one attached; false when none was. */
  readonly detachLast: () => boolean
  readonly clear: () => void
  /** Keeps only the attached tiles `keep` says are still there. */
  readonly retain: (keep: (id: string) => boolean) => void
  readonly setPicking: (picking: boolean) => void
}

export function useAttached(): Attached {
  const [ids, setIds] = useState<readonly string[]>([])
  const [picking, setPicking] = useState(false)
  const attach = useCallback((id: string) => {
    setIds((now) => (now.includes(id) ? now : [...now, id]))
    setPicking(false)
  }, [])
  const detach = useCallback((id: string) => setIds((now) => now.filter((one) => one !== id)), [])
  const detachLast = () => {
    if (ids.length === 0) return false
    setIds(ids.slice(0, -1))
    return true
  }
  const clear = useCallback(() => setIds([]), [])
  // The same list when none goes, so a pass that drops nothing draws nothing again.
  const retain = useCallback((keep: (id: string) => boolean) => setIds((now) => (now.every(keep) ? now : now.filter(keep))), [])
  return { ids, picking, attach, detach, detachLast, clear, retain, setPicking }
}
