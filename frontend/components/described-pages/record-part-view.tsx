'use client'

/**
 * PRD-300 §5.2 (US-221): one of the six record components of a module's page, drawn from the message by the
 * renderer's implementation (lib/a2ui/record-implementations.tsx), inside a wrapper marked `dp-<component id>` as a
 * module's page always was. Each component keeps its own body; only where its properties come from changed. A part
 * the renderer accepted but the page cannot read draws nothing.
 */
import type { ReactNode } from 'react'

import type { PageComponent } from '@/lib/described-pages/types'

import { PageButton } from './page-button'
import { RecordDetail } from './record'
import { RecordForm } from './record-form'
import { RecordList } from './record-list'
import { Tiles } from './tiles'
import { Timeline } from './timeline'

function drawn(component: PageComponent, raise: () => void): ReactNode {
  switch (component.component) {
    case 'Tiles':
      return <Tiles component={component} />
    case 'RecordList':
      return <RecordList component={component} />
    case 'Record':
      return <RecordDetail component={component} />
    case 'RecordForm':
      return <RecordForm component={component} />
    case 'Timeline':
      return <Timeline component={component} />
    case 'Button':
      return <PageButton component={component} raise={raise} />
  }
}

interface RecordPartViewProps {
  readonly id: string
  readonly component: PageComponent | null
  /** Raises the part's A2UI action (a `Button`'s); the page's host acts on it. */
  readonly raise: () => void
}

export function RecordPartView({ id, component, raise }: RecordPartViewProps) {
  if (component === null) return null
  return <div data-testid={`dp-${id}`}>{drawn(component, raise)}</div>
}
