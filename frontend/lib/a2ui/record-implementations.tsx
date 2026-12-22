'use client'

/**
 * PRD-300 §5.2 and §5.14 (US-221): the React implementation of each of the six record components a module's page may
 * hold, one for each API of ./apis.ts, in the catalogue's order. Each draws the component the module's page always
 * drew (components/described-pages/), from the properties the renderer holds for it: the binder has checked them
 * against the catalogue, and the page reads them once more with its own reader (`recordPartOf`), so a component is
 * drawn only from a shape it knows.
 *
 * A `Button`'s `action` is A2UI's event: the binder hands the implementation a function that raises it, and the
 * surface hands the raised action to the page's host (components/described-pages/page-actions.tsx).
 *
 * Client only: the A2UI libraries need a DOM.
 */
import { createComponentImplementation, type ReactCatalogComponent } from '@a2ui/react'

import { RecordPartView } from '@/components/described-pages/record-part-view'
import { recordPartOf } from '@/lib/described-pages/record-parts'

import { ButtonApi, RecordApi, RecordFormApi, RecordListApi, TilesApi, TimelineApi } from './apis'

/** What the renderer holds for one component: its id, its name and its properties as the message gave them. */
interface HeldComponent {
  readonly id: string
  readonly type: string
  readonly properties: Readonly<Record<string, unknown>>
}

const NOTHING_TO_RAISE = (): void => undefined

function Held({ model, raise = NOTHING_TO_RAISE }: { model: HeldComponent; raise?: () => void }) {
  const component = recordPartOf({ ...model.properties, id: model.id, component: model.type })
  return <RecordPartView id={model.id} component={component} raise={raise} />
}

export const ModuleTiles = createComponentImplementation(TilesApi, ({ context }) => <Held model={context.componentModel} />)

export const ModuleRecordList = createComponentImplementation(RecordListApi, ({ context }) => (
  <Held model={context.componentModel} />
))

export const ModuleRecord = createComponentImplementation(RecordApi, ({ context }) => <Held model={context.componentModel} />)

export const ModuleRecordForm = createComponentImplementation(RecordFormApi, ({ context }) => (
  <Held model={context.componentModel} />
))

export const ModuleTimeline = createComponentImplementation(TimelineApi, ({ context }) => (
  <Held model={context.componentModel} />
))

export const ModuleButton = createComponentImplementation(ButtonApi, ({ props, context }) => (
  <Held model={context.componentModel} raise={() => void props.action()} />
))

/** The six implementations, in the catalogue's order. */
export const RECORD_IMPLEMENTATIONS: readonly ReactCatalogComponent[] = [
  ModuleTiles,
  ModuleRecordList,
  ModuleRecord,
  ModuleRecordForm,
  ModuleTimeline,
  ModuleButton,
]
