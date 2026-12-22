'use client'

/**
 * PRD-300 §5.14 (US-210) — the one thing a screen mounts to draw a dashboard: `DashboardSurface({messages, data,
 * tile, onProblem})`. It wraps Data's `PageSurface` with the dashboard catalogue and the page's `TileProvider`
 * (./live-surface.tsx).
 *
 * Drawn in the browser only. A `'use client'` file is still rendered once on the server, and the A2UI libraries
 * define custom elements and read the DOM (their React host extends `HTMLElement`, their web core pulls in Lit). So
 * the live surface is loaded with a dynamic import that the server never renders, and it is mounted only after this
 * component's first effect; until then the page's loading look is drawn. A server render draws no tile.
 */
import dynamic from 'next/dynamic'
import { useEffect, useState } from 'react'

import { LoadingState } from '@/components/shared/loading-state'
import { LOADING_DASHBOARD } from '@/lib/dashboards/labels'

import type { DashboardSurfaceProps } from './live-surface'

export type { DashboardSurfaceProps } from './live-surface'

function SurfaceLoading() {
  return <LoadingState variant="spinner" label={LOADING_DASHBOARD} />
}

const LiveSurface = dynamic(() => import('./live-surface').then((module) => module.LiveSurface), {
  ssr: false,
  loading: SurfaceLoading,
})

export function DashboardSurface(props: DashboardSurfaceProps) {
  const [inBrowser, setInBrowser] = useState(false)
  useEffect(() => setInBrowser(true), [])
  if (!inBrowser) return <SurfaceLoading />
  return <LiveSurface {...props} />
}
