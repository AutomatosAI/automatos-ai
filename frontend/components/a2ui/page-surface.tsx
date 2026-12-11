'use client'

/**
 * PRD-300 §5.14 (US-208) — draws one page with the A2UI project's React renderer. It has no look of its own: each
 * component is drawn by the catalogue's implementation of its name (`pagesCatalog`, lib/a2ui/catalog.ts).
 *
 * It owns one message processor for the catalogue it is given, with the library's strict checks (no unknown
 * component, no missing root, no orphan, no dangling child). It gives the processor the read's `messages` once,
 * applies `data` (the `/data` message) whenever it changes, and draws the surface with the library's `A2uiSurface`.
 * When `messages` change (another surface, or a new version of the same one: a dashboard keeps its surface id from
 * version to version) it starts again with a new processor. They are compared by content, so a new array holding
 * the same messages draws nothing again.
 *
 * A message the library refuses is never half drawn: the surface is dropped, nothing is drawn, and `onProblem` is
 * told one sentence (lib/dashboards/labels.ts). It never throws to the page. The library's host elements need a
 * DOM: this file, and everything that imports the libraries, runs in the browser only.
 *
 * A component that raises its action (a module page's `Button`, US-221) reaches `onAction` as a `PageAction`: the
 * event's name, its context and the id of the component. The surface acts on nothing itself; the page's host does.
 * The latest `onAction` is the one told, so a new listener does not start the surface again.
 *
 * The library draws its first frame empty and fills it on the next: a test waits for what it asserts.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { A2uiSurface, type ReactCatalogComponent } from '@a2ui/react'
import {
  MessageProcessor,
  STRICT_VALIDATION,
  type ActionListener,
  type ActionPayload,
  type MessageProcessorOptions,
  type SurfaceModel,
} from '@a2ui/web_core'

import type { PagesCatalog } from '@/lib/a2ui/catalog'
import type { PageAction, PageActionListener } from '@/lib/a2ui/page-action'
import { FIGURES_REFUSED, SURFACE_REFUSED } from '@/lib/dashboards/labels'
import type { DataMessage, PageMessage } from '@/lib/dashboards/types'

export interface PageSurfaceProps {
  readonly catalog: PagesCatalog
  /** The read's messages: the stored `createSurface` with its data model. Empty draws nothing. */
  readonly messages: readonly PageMessage[]
  /** The latest `/data` message for the same surface; one for another surface is left alone. */
  readonly data?: DataMessage | null
  /** Told one sentence when the library refuses a message. */
  readonly onProblem?: (sentence: string) => void
  /** Told each action a component raises: the host decides what it does. */
  readonly onAction?: PageActionListener
}

interface Drawn {
  readonly processor: MessageProcessor<ReactCatalogComponent> | null
  readonly surface: SurfaceModel<ReactCatalogComponent> | null
}

const NOTHING: Drawn = Object.freeze({ processor: null, surface: null })
const OPTIONS: MessageProcessorOptions = Object.freeze({ validationConfig: STRICT_VALIDATION })

/** The surface the messages create, or '' when they create none. */
function surfaceIdOf(messages: readonly PageMessage[]): string {
  return messages[0]?.createSurface.surfaceId ?? ''
}

/** The library's action as the host is told it: its name, its context and the component that raised it. */
export function pageActionOf(payload: ActionPayload): PageAction {
  return { name: payload.name, context: payload.context, sourceComponentId: payload.sourceComponentId }
}

/** A processor holding the messages' surface, or null (and the processor disposed) when the library refuses one. */
function drawnFrom(
  catalog: PagesCatalog,
  messages: readonly PageMessage[],
  surfaceId: string,
  onAction: ActionListener,
): Drawn | null {
  const processor = new MessageProcessor<ReactCatalogComponent>([catalog], onAction, OPTIONS)
  const refused = processor.processMessagesWithErrors(messages)
  const surface = processor.getSurface(surfaceId) ?? null
  if (refused.length > 0 || surface === null) {
    processor.dispose()
    return null
  }
  return { processor, surface }
}

/** Keeps the latest value of a prop for an effect that must not re-run when it changes. */
function useLatest<T>(value: T) {
  const ref = useRef(value)
  ref.current = value
  return ref
}

export function PageSurface({ catalog, messages, data, onProblem, onAction }: PageSurfaceProps) {
  const [drawn, setDrawn] = useState<Drawn>(NOTHING)
  const latestMessages = useLatest(messages)
  const latestProblem = useLatest(onProblem)
  const latestAction = useLatest(onAction)
  const surfaceId = surfaceIdOf(messages)
  const content = useMemo(() => JSON.stringify(messages), [messages])

  useEffect(() => {
    if (surfaceId === '') {
      setDrawn(NOTHING)
      return undefined
    }
    const raised: ActionListener = (payload) => latestAction.current?.(pageActionOf(payload))
    const next = drawnFrom(catalog, latestMessages.current, surfaceId, raised)
    if (next === null) latestProblem.current?.(SURFACE_REFUSED)
    setDrawn(next ?? NOTHING)
    return () => next?.processor?.dispose()
  }, [catalog, surfaceId, content, latestMessages, latestProblem, latestAction])

  useEffect(() => {
    const processor = drawn.processor
    if (processor === null || !data || data.updateDataModel.surfaceId !== surfaceId) return
    if (processor.processMessagesWithErrors([data]).length === 0) return
    latestProblem.current?.(FIGURES_REFUSED)
    setDrawn(NOTHING)
  }, [drawn.processor, data, surfaceId, latestProblem])

  return drawn.surface === null ? null : <A2uiSurface surface={drawn.surface} />
}
