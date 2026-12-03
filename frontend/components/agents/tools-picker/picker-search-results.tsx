'use client'

/**
 * PRD-286 Wave 3 — under the agent Tools tab's search box: what the catalogue matched (each with
 * Connect), and the one line that says how the last connect came out.
 */
import type { ReactNode } from 'react'

import { TileGrid } from '@/components/agents/page/tab-layout'
import type { TileSize } from '@/components/agents/page/tab-layout'
import { cn } from '@/lib/utils'
import type { PickerApp } from './agent-tool'
import { NO_MATCHES, SEARCHING, SEARCH_FAILED, SEARCH_HINT } from './picker-copy'
import { MatchRow } from './picker-rows'
import type { PickerNotice } from './use-picker-connect'
import type { PickerSearch } from './use-picker-search'

interface SearchResultsProps {
  readonly search: PickerSearch
  readonly connectFor: (app: PickerApp) => ReactNode
  /** The matches' tile size: the same as the apps' (PRD-291 §4.9a). */
  readonly tile: TileSize
}

function SearchLine({ text }: { text: string }) {
  return <p className="text-xs text-muted-foreground" data-testid="picker-search-line">{text}</p>
}

const SEARCH_LINES = {
  hint: SEARCH_HINT,
  searching: SEARCHING,
  failed: SEARCH_FAILED,
  none: NO_MATCHES,
} as const

/** Nothing until a letter is typed; a hint for one; then searching, the matches, or why there are none. */
export function SearchResults({ search, connectFor, tile }: SearchResultsProps) {
  if (search.state === 'empty') return null
  if (search.state !== 'matches') return <SearchLine text={SEARCH_LINES[search.state]} />
  return (
    <TileGrid tile={tile} testId="picker-matches">
      {search.matches.map((app) => (
        <MatchRow key={app.name} app={app} connect={connectFor(app)} />
      ))}
    </TileGrid>
  )
}

export function PickerNoticeLine({ notice }: { notice: PickerNotice | null }) {
  if (!notice) return null
  return (
    <p
      role="status"
      data-testid="picker-notice"
      data-tone={notice.tone}
      className={cn('text-sm', notice.tone === 'done' ? 'text-[hsl(var(--success))]' : 'text-destructive')}
    >
      {notice.text}
    </p>
  )
}
