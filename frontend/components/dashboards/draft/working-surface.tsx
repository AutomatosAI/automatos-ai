'use client'

/**
 * PRD-300, the "Tell Auto" bar (A3) — the dashboard while Auto works on a sentence with no tile attached: the browser
 * cannot know which tiles Auto will touch, so the whole surface carries the sheen (a still hatch where motion is
 * reduced) and the tag "Changing", in words. The wrapper is always there, so the dashboard under it is never drawn
 * afresh when Auto starts or stops.
 */
import type { ReactNode } from 'react'

import { Sheen } from '@/components/dashboards/tiles/tile-marks'
import { MARK_CHANGING } from '@/lib/dashboards/labels-tell-auto'

export function WorkingSurface({ changing, children }: { changing: boolean; children: ReactNode }) {
  return (
    <div className="relative rounded-xl" aria-busy={changing} data-testid="working-surface" data-changing={changing}>
      {children}
      {changing && <Sheen className="z-[2]" />}
      {changing && (
        <span className="absolute -top-2.5 left-3 z-[3] inline-flex h-[22px] items-center rounded-full bg-accent px-2 text-[11px] font-medium text-accent-foreground">
          {MARK_CHANGING}
        </span>
      )}
    </div>
  )
}
