'use client'

/**
 * PRD-266 US-005b — the "Pair this browser" gate (§4.3), mounted by LocalAuthProvider.
 *
 * On a local install in paired mode a browser with no device token sees PairBrowserScreen
 * instead of the app; once it pairs, or whenever it holds a token, it sees the app. In SaaS, and
 * on a local install that is off or open, it is the app, unchanged (hooks/use-mobile-devices.ts).
 *
 * Stateless public paths (/safe-mode, /verify, /verify/(.*), exact /go/pair) stay open to an
 * unpaired browser without fetching discovery (lib/public-routes.ts).
 */
import { usePathname } from 'next/navigation'
import type { ReactNode } from 'react'

import { useBrowserPairing } from '@/hooks/use-mobile-devices'
import { isStatelessPublicPath } from '@/lib/public-routes'

import { PairBrowserScreen } from './pair-browser-screen'

export function PairBrowserGate({ children }: { children: ReactNode }) {
  const pathname = usePathname()
  const isPublic = isStatelessPublicPath(pathname)
  const { needsPairing, keepPairing } = useBrowserPairing({ enabled: !isPublic })
  if (isPublic || !needsPairing) return <>{children}</>
  return <PairBrowserScreen onPaired={keepPairing} />
}
