'use client'

/**
 * PRD-300 §5.14 (US-210, US-230, US-231) — the frame every `Stat`, `Chart`, `Table`, `List` and `Progress` sits in: its
 * label, its content, the state line, the source line and the menu.
 *
 * - It reads its feed's state from the surface's data at `/feeds/<feed>` and asks `tileStateOf` what to say. States
 *   1 to 9 come from the feed: a tile that still has figures keeps them, drawn quieter and dated, under the state's
 *   line; a tile with none shows the line alone (its content drawn empty).
 * - States 10 to 12 come from the page (`TileContextValue`): "Refreshing" beside the label of a tile whose source is
 *   a connected app, the old figures kept; "Changed, not saved" with a dashed `info` edge; "Selected" with a
 *   `primary` edge. Each has its words, never colour alone. Keyboard focus draws the `ring` outline on top.
 * - The source line is always there while the feed has a state: `App · What it asks · when`.
 * - PRD-300 D24: while the dashboard is edited (./part-editing.tsx), the label is the editor's, a title changed by
 *   clicking it, in the same look.
 */
import { Loader2 } from 'lucide-react'
import type { ReactNode } from 'react'

import { CHANGED_NOT_SAVED, REFRESHING, SELECTED } from '@/lib/dashboards/labels'
import { tileStateOf, type TileState } from '@/lib/dashboards/tile-state'
import type { FeedState } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { usePartEditing } from './part-editing'
import { sourceLineOf } from './source-line'
import { useSurfaceFacts } from './surface-context'
import { useTileContext } from './tile-context'
import { TileMenu } from './tile-menu'
import { TileStateLine } from './tile-state-line'
import { useFeedState } from './use-feed-state'

/** What a tile's content is told by its frame. */
export interface TileView {
  /** The feed's state, or undefined (no feed, or no state yet). */
  readonly feed: FeedState | undefined
  /** False when the tile shows its state's line alone: its content is drawn empty. */
  readonly showsFigures: boolean
}

/** States whose kept figures are drawn quieter: the figures are not current. */
const QUIET_KINDS = new Set(['stale', 'failed', 'not_connected', 'unavailable'])

export interface TileFrameProps {
  readonly componentId: string
  readonly label: string
  /** The feed the tile names, or null for a tile whose values are written into the page. */
  readonly feedKey: string | null
  readonly children: (view: TileView) => ReactNode
}

const TILE_TITLE = 'min-w-0 flex-1 text-[13px] font-semibold leading-[1.3]'

/** The tile's label: the editor's title while the dashboard is edited. */
function TileTitle({ componentId, label }: { componentId: string; label: string }) {
  const editing = usePartEditing()
  if (editing === null) return <h3 className={TILE_TITLE}>{label}</h3>
  return <>{editing.title({ id: componentId, words: label, className: TILE_TITLE, level: 3 })}</>
}

/** A tile with no feed draws what the page holds, as working. */
const NO_FEED_STATE: TileState = {
  kind: 'working', showsFigures: true, line: null, since: null, action: null, askWords: null,
}

function Flags({ changed, selected }: { changed: boolean; selected: boolean }) {
  if (!changed && !selected) return null
  return (
    <div className="absolute -top-2.5 left-3 flex gap-1.5">
      {changed && (
        <span className="inline-flex h-[22px] items-center rounded-full bg-info px-2 text-[11.5px] font-medium text-info-foreground">
          {CHANGED_NOT_SAVED}
        </span>
      )}
      {selected && (
        <span className="inline-flex h-[22px] items-center rounded-full bg-primary px-2 text-[11.5px] font-medium text-primary-foreground">
          {SELECTED}
        </span>
      )}
    </div>
  )
}

function RefreshingMark() {
  return (
    <span className="inline-flex items-center gap-[5px] font-mono text-[10.5px] text-muted-foreground">
      <Loader2 aria-hidden className="h-[11px] w-[11px] animate-spin" />
      {REFRESHING}
    </span>
  )
}

export function TileFrame({ componentId, label, feedKey, children }: TileFrameProps) {
  const feed = useFeedState(feedKey)
  const page = useTileContext()
  const { appOfFeed } = useSurfaceFacts()
  const now = new Date()
  const state = feedKey === null ? NO_FEED_STATE : tileStateOf(feed, { manager: page.canManage, now })
  const showsFigures = state.kind === 'working' || state.showsFigures
  const refreshing = page.refreshing && feed?.source.kind === 'tool'
  const changed = page.changedIds.has(componentId)
  const selected = page.selectedId === componentId
  return (
    <section
      aria-label={label}
      tabIndex={0}
      data-tile-state={state.kind}
      className={cn(
        'relative flex min-w-0 flex-col gap-2.5 rounded-lg border border-border bg-card px-4 pb-3 pt-3.5 text-card-foreground',
        'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-[3px] focus-visible:outline-ring',
        changed && 'border-[1.5px] border-dashed border-info',
        selected && 'border-[1.5px] border-solid border-primary',
      )}
    >
      <Flags changed={changed} selected={selected} />
      <div className="flex min-h-[22px] items-center gap-2">
        <TileTitle componentId={componentId} label={label} />
        {refreshing && <RefreshingMark />}
        <TileMenu componentId={componentId} label={label} />
      </div>
      <div className="flex min-h-0 flex-1 flex-col gap-1.5">
        <div className={cn('flex min-w-0 flex-col gap-1.5', showsFigures && QUIET_KINDS.has(state.kind) && 'opacity-50')}>
          {children({ feed, showsFigures })}
        </div>
        {state.since && <p className="font-mono text-[10.5px] leading-[1.5] text-muted-foreground">{state.since}</p>}
      </div>
      <TileStateLine state={state} app={feedKey === null ? undefined : appOfFeed[feedKey]} onRefresh={page.onRefresh} />
      {feed && <p className="break-words font-mono text-[10.5px] leading-[1.45] text-muted-foreground">{sourceLineOf(feed, now)}</p>}
    </section>
  )
}
