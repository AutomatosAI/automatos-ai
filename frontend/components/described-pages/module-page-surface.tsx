'use client'

/**
 * PRD-300 §5.14 (US-221): the one thing a module's page mounts to draw its message, `ModulePageSurface({message})`,
 * as the dashboards mount theirs (components/dashboards/tiles/dashboard-surface.tsx).
 *
 * Drawn in the browser only: the A2UI libraries define custom elements and read the DOM. So the live surface
 * (./live-module-surface.tsx) is loaded with a dynamic import the server never renders, and mounted only after this
 * component's first effect; until then the page's loading look is drawn. Nothing that imports `@a2ui/*` runs on the
 * server.
 */
import dynamic from 'next/dynamic'
import { useEffect, useState } from 'react'

import { LoadingState } from '@/components/shared/loading-state'
import { LOADING_DESCRIBED_PAGE } from '@/lib/described-pages/labels'

import type { ModulePageSurfaceProps } from './live-module-surface'

function SurfaceLoading() {
  return <LoadingState variant="page" label={LOADING_DESCRIBED_PAGE} />
}

const LiveModuleSurface = dynamic(() => import('./live-module-surface').then((module) => module.LiveModuleSurface), {
  ssr: false,
  loading: SurfaceLoading,
})

export function ModulePageSurface(props: ModulePageSurfaceProps) {
  const [inBrowser, setInBrowser] = useState(false)
  useEffect(() => setInBrowser(true), [])
  if (!inBrowser) return <SurfaceLoading />
  return <LiveModuleSurface {...props} />
}
