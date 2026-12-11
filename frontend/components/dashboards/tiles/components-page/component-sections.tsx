'use client'

/**
 * PRD-300 §5.14 (US-218) — the parts of the components page: a section's head (the component's name, the tokens it
 * paints from and its sizes), one sample drawn through `DashboardSurface`, and the captions of the states.
 */
import type { ReactNode } from 'react'

import type { DashboardComponentName } from '@/lib/a2ui/limits'
import { COMPONENT_NOTES, COMPONENT_TOKENS } from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'

import { DashboardSurface } from '../dashboard-surface'
import type { TileContextValue } from '../tile-context'

export function SectionHead({ name }: { name: DashboardComponentName }) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
      <h2 className="font-serif text-[20px] font-medium">{name}</h2>
      <span className="flex flex-wrap items-center gap-1.5 font-mono text-[10.5px] leading-[1.5] text-muted-foreground">
        {COMPONENT_TOKENS[name].map((token) => (
          <code key={token} className="rounded bg-secondary px-1.5 py-px text-[11.5px]">
            {token}
          </code>
        ))}
        <span>{COMPONENT_NOTES[name]}</span>
      </span>
    </div>
  )
}

export function Caption({ children }: { children: ReactNode }) {
  return <p className="font-mono text-[10.5px] uppercase tracking-[0.1em] text-muted-foreground">{children}</p>
}

export function Section({ children }: { children: ReactNode }) {
  return <section className="flex flex-col gap-2.5">{children}</section>
}

export function Sample({ message, tile }: { message: PageMessage; tile: TileContextValue }) {
  return <DashboardSurface messages={[message]} tile={tile} />
}
