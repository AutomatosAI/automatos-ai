'use client'

import type { ReactNode } from 'react'

import { MAIN_CONTENT_ID, SkipLink } from '@/components/layout/skip-link'
import { frameSlotDraws } from '@/lib/theme-host/chrome-on-screen'

import { PageBoundary } from './page-boundary'
import { ThemeErrorBoundary } from './theme-error-boundary'
import { useThemeHost } from './theme-host-context'

interface ThemeFrameSlotProps {
  /** The core's own chrome, drawn when no theme frame is active, or when the frame throws. */
  fallback: ReactNode
  /** The page, drawn inside the theme's frame. */
  children: ReactNode
  /** frame@1 props (plan §2.2): MainLayout's full-bleed flag and Auto's widget, handed to the frame. */
  fullBleed?: boolean
  autoWidget?: ReactNode
}

/**
 * PRD-261 A-01, A-04a — the frame slot. With no theme host or no active frame, it draws
 * `fallback` as it is. While the host is loading a theme (it loads only under an installed theme's
 * style, and reports 'loading' from the first render under one) it draws nothing, as MainLayout
 * does while the layout is pending (P260-FX-25, M69): the page would mount in the fallback and
 * again in the frame, running its effects twice. With an active frame, the frame draws around the
 * page inside a boundary that falls back to `fallback` and tells the host if the frame throws; the
 * page itself sits inside its own boundary (PageBoundary), so a page that throws shows the core's
 * error UI inside the frame and never takes the theme down.
 *
 * PRD-291 §4.10: the choice is lib/theme-host/chrome-on-screen.ts's `frameSlotDraws`, the rule useSubEntriesDrawn
 * reads too.
 */
export function ThemeFrameSlot({ fallback, children, fullBleed, autoWidget }: ThemeFrameSlotProps) {
  const host = useThemeHost()
  const draws = frameSlotDraws(host)
  if (draws === 'nothing') return null
  const Frame = host?.frame ?? null
  if (draws === 'core' || host === null || Frame === null) return <>{fallback}</>
  return (
    <ThemeErrorBoundary fallback={fallback} onError={host.reportRenderFailure}>
      <SkipLink />
      <Frame fullBleed={fullBleed} autoWidget={autoWidget}>
        <div
          id={MAIN_CONTENT_ID}
          tabIndex={-1}
          className={fullBleed ? 'flex-1 min-h-0 flex flex-col focus:outline-none' : 'focus:outline-none'}
        >
          <PageBoundary>{children}</PageBoundary>
        </div>
      </Frame>
    </ThemeErrorBoundary>
  )
}
