'use client'

/**
 * PRD-300 §5.14 (US-210) — the surface itself, in the browser: Data's `PageSurface` with the dashboard catalogue,
 * inside the page's `TileProvider` and the facts the surface measures and reads once (the dashboard's own width,
 * measured on its outer box; the app each tool feed reads). A message the library refuses draws one sentence and
 * nothing else; the sentence belongs to those messages, so a new version that draws clears it.
 *
 * A screen draws again for reasons of its own (each key typed in the "Tell Auto" bar, while a dashboard is edited).
 * A new array of the same messages is the same page: the facts keep their identity, so no tile or chart is drawn again.
 *
 * Imported only through ./dashboard-surface.tsx, which loads it in the browser.
 */
import { useCallback, useMemo, useRef, useState } from 'react'

import { PageSurface } from '@/components/a2ui/page-surface'
import { dashboardCatalog } from '@/lib/a2ui/dashboard-catalog'
import { feedsOf, sourceKindOf } from '@/lib/dashboards/document'
import type { DataMessage, PageMessage } from '@/lib/dashboards/types'
import { isRecord, isString } from '@/lib/described-pages/guards'

import { SurfaceFactsContext, type SurfaceFacts } from './surface-context'
import { TileProvider, type TileContextValue } from './tile-context'
import { useElementWidth } from './use-element-width'

export interface DashboardSurfaceProps {
  /** The read's (or the draft's) messages: the `createSurface` with its data model. Empty draws nothing. */
  readonly messages: readonly PageMessage[]
  /** The latest `/data` message for the same surface. */
  readonly data?: DataMessage | null
  /** What the page tells the tiles. */
  readonly tile: TileContextValue
  /** Told the sentence when the library refuses a message, besides the sentence drawn in place of the page. */
  readonly onProblem?: (sentence: string) => void
}

const TOOL = 'tool'

/** Feed key → the app a tool feed reads, as the page declares it. */
export function appsOfFeeds(message: PageMessage | undefined): Readonly<Record<string, string>> {
  if (message === undefined) return {}
  const entries = Object.entries(feedsOf(message)).flatMap(([key, feed]) => {
    const app = isRecord(feed.source) ? feed.source.app : undefined
    return sourceKindOf(feed) === TOOL && isString(app) ? [[key, app] as const] : []
  })
  return Object.freeze(Object.fromEntries(entries))
}

interface Problem {
  readonly content: string
  readonly sentence: string
}

/** `messages`, as the same array for as long as it holds the same messages. */
function useSteady(messages: readonly PageMessage[]): readonly PageMessage[] {
  const kept = useRef(messages)
  const same = kept.current.length === messages.length && messages.every((message, at) => message === kept.current[at])
  if (!same) kept.current = messages
  return kept.current
}

export function LiveSurface({ messages: given, data, tile, onProblem }: DashboardSurfaceProps) {
  const messages = useSteady(given)
  const box = useRef<HTMLDivElement>(null)
  const width = useElementWidth(box)
  const content = useMemo(() => JSON.stringify(messages), [messages])
  const [problem, setProblem] = useState<Problem | null>(null)
  const facts = useMemo<SurfaceFacts>(
    () => ({ look: 'dashboard', width, appOfFeed: appsOfFeeds(messages[0]) }),
    [width, messages],
  )

  const refused = useCallback(
    (sentence: string) => {
      setProblem({ content, sentence })
      onProblem?.(sentence)
    },
    [content, onProblem],
  )

  const shown = problem !== null && problem.content === content ? problem.sentence : null
  return (
    <TileProvider value={tile}>
      <SurfaceFactsContext.Provider value={facts}>
        <div ref={box} className="flex min-w-0 flex-col gap-4">
          {shown && (
            <p role="alert" className="rounded-lg border border-border bg-card px-4 py-3 text-sm text-foreground">
              {shown}
            </p>
          )}
          <PageSurface catalog={dashboardCatalog} messages={messages} data={data} onProblem={refused} />
        </div>
      </SurfaceFactsContext.Provider>
    </TileProvider>
  )
}
