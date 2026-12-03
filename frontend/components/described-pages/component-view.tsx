'use client'

/**
 * PRD-288 §11.4 — one component of a page document, drawn by its catalogue entry inside a wrapper marked
 * `dp-<component id>`. A container draws its children by id, down from `root`; the document was checked to
 * be a tree (lib/described-pages/parse-document.ts), so the walk ends.
 */
import type { ReactNode } from 'react'

import type { PageComponent } from '@/lib/described-pages/types'

import { Columns } from './columns'
import { Heading } from './heading'
import { PageButton } from './page-button'
import { RecordDetail } from './record'
import { RecordForm } from './record-form'
import { RecordList } from './record-list'
import { useDescribedPage } from './scope'
import { Stack } from './stack'
import { Text } from './text'
import { Tiles } from './tiles'
import { Timeline } from './timeline'

function childrenOf(ids: readonly string[]): ReactNode {
  return ids.map((id) => <ComponentView key={id} id={id} />)
}

function drawn(component: PageComponent): ReactNode {
  switch (component.component) {
    case 'Stack':
      return <Stack>{childrenOf(component.children)}</Stack>
    case 'Columns':
      return <Columns count={component.children.length}>{childrenOf(component.children)}</Columns>
    case 'Heading':
      return <Heading text={component.text} />
    case 'Text':
      return <Text text={component.text} />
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
      return <PageButton component={component} />
  }
}

export function ComponentView({ id }: { id: string }) {
  const { components } = useDescribedPage()
  const component = components.get(id)
  if (component === undefined) return null
  return <div data-testid={`dp-${id}`}>{drawn(component)}</div>
}
