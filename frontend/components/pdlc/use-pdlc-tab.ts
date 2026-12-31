'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { usePathname } from 'next/navigation'

export type PdlcTab = 'apps' | 'targets' | 'clusters' | 'reviews' | 'compound'
type ShownTab = Exclude<PdlcTab, 'clusters'>

const TAB_HREF: Readonly<Record<ShownTab, string>> = {
  apps: '/pdlc',
  targets: '/pdlc/targets',
  reviews: '/pdlc/reviews',
  compound: '/pdlc/compound',
}

function shownTab(tab: string | null | undefined): ShownTab | null {
  if (tab === 'clusters') return 'targets'
  return tab && tab in TAB_HREF ? (tab as ShownTab) : null
}

function tabOfPath(pathname: string | null | undefined): ShownTab | null {
  if (pathname === '/pdlc/clusters') return 'targets'
  return (Object.keys(TAB_HREF) as ShownTab[]).find((tab) => TAB_HREF[tab] === pathname) ?? null
}

/**
 * Which PDLC tab is open. The address follows the tab without a page change (`history.replaceState`, which Next
 * reads into `usePathname`), so what someone typed on one tab is still there when they come back to it. `opened`
 * holds the tabs opened so far: one with something to type in stays drawn, hidden, for the same reason.
 */
export function usePdlcTab(initialTab?: PdlcTab) {
  const pathname = usePathname()
  const [activeTab, setActiveTab] = useState<ShownTab>(() => {
    const asked = typeof window === 'undefined' ? null : new URLSearchParams(window.location.search).get('tab')
    return shownTab(asked) ?? tabOfPath(pathname) ?? shownTab(initialTab) ?? 'apps'
  })
  const [opened, setOpened] = useState<ReadonlySet<ShownTab>>(() => new Set([activeTab]))
  const lastPathRef = useRef(pathname)

  const show = useCallback((tab: ShownTab) => {
    setActiveTab(tab)
    setOpened((prev) => (prev.has(tab) ? prev : new Set([...prev, tab])))
  }, [])

  useEffect(() => {
    if (lastPathRef.current === pathname) return
    lastPathRef.current = pathname
    const tab = tabOfPath(pathname)
    if (tab) show(tab)
  }, [pathname, show])

  const selectTab = useCallback((next: string) => {
    const tab = shownTab(next)
    if (!tab) return
    show(tab)
    const { pathname: shown, search } = window.location
    if (shown !== TAB_HREF[tab] || new URLSearchParams(search).has('tab')) {
      window.history.replaceState(null, '', TAB_HREF[tab])
    }
  }, [show])

  return { activeTab, opened, selectTab }
}
