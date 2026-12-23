'use client'

import { useCallback, useState } from 'react'

export interface OpenGroups {
  readonly isOpen: (key: string) => boolean
  readonly toggle: (key: string) => void
}

/** Which groups of runs are open (PRD-315 4.1). All start closed; a refresh of the list keeps the ones opened. */
export function useOpenGroups(): OpenGroups {
  const [opened, setOpened] = useState<ReadonlySet<string>>(new Set())
  const isOpen = useCallback((key: string) => opened.has(key), [opened])
  const toggle = useCallback((key: string) => {
    setOpened((now) => new Set(now.has(key) ? Array.from(now).filter((other) => other !== key) : [...Array.from(now), key]))
  }, [])
  return { isOpen, toggle }
}
