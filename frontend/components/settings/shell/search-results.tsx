'use client'

/**
 * PRD-293 §4.8, US-307 — what "Search settings" found: how many, then each kind under its heading ("Sections",
 * later "Settings"), each result showing where it lives with the matched words marked. The selected result (moved
 * with the arrow keys) is drawn like the open section's row.
 *
 * Opening a result tells the open section the hash it names (./use-address-hash.ts), so a setting on the section
 * already open, even one in its folded Advanced card, is opened and brought into view. A click the leave question
 * stops never gets this far.
 */
import Link from 'next/link'

import { cn } from '@/lib/utils'

import { GROUP_HEADING_CLASS, ROW_FOCUS_CLASS } from './section-list'
import { SEARCH_HEADINGS, SEARCH_HINT, nothingFound, searchCount } from './settings-copy'
import { SETTINGS_ICONS } from './settings-icons'
import { SEARCH_KINDS } from './settings-search'
import { announceHash } from './use-address-hash'
import type { SettingsSearchHit, SettingsSearchResults } from './settings-search'

function MarkedLabel({ hit }: { readonly hit: SettingsSearchHit }) {
  const { label } = hit.entry
  const [start, end] = hit.match
  return (
    <span className="text-[13.5px] font-medium text-foreground">
      {label.slice(0, start)}
      {end > start && <mark className="rounded-sm bg-warning/40 px-0.5 text-foreground">{label.slice(start, end)}</mark>}
      {label.slice(end)}
    </span>
  )
}

interface ResultRowProps {
  readonly hit: SettingsSearchHit
  readonly selected: boolean
  readonly onOpen?: () => void
}

function ResultRow({ hit, selected, onOpen }: ResultRowProps) {
  const Icon = SETTINGS_ICONS[hit.entry.icon]
  const open = () => {
    announceHash(hit.entry.href)
    onOpen?.()
  }
  return (
    <Link
      href={hit.entry.href}
      onClick={open}
      data-testid="settings-search-result"
      data-selected={selected ? 'true' : undefined}
      className={cn(
        'flex items-start gap-2.5 rounded-lg border px-2.5 py-2 no-underline',
        ROW_FOCUS_CLASS,
        selected ? 'border-border bg-secondary' : 'border-transparent hover:bg-secondary/50',
      )}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      <span className="flex min-w-0 flex-col gap-0.5">
        <MarkedLabel hit={hit} />
        <span className="text-xs text-muted-foreground">{hit.entry.where}</span>
      </span>
    </Link>
  )
}

export interface SearchResultsProps {
  readonly query: string
  readonly results: SettingsSearchResults
  /** The selected result's place in `results.ordered`. */
  readonly selected: number
  readonly onOpen?: () => void
}

export function SearchResults({ query, results, selected, onOpen }: SearchResultsProps) {
  const selectedHit = results.ordered[selected]
  return (
    <div data-testid="settings-search-results">
      <p role="status" className="m-0 px-2.5 pt-2 text-xs text-muted-foreground">
        {searchCount(results.byKind.section.length, results.byKind.setting.length)}
      </p>
      {results.ordered.length === 0 && (
        <p className="m-0 px-2.5 pt-3 text-sm text-muted-foreground">{nothingFound(query.trim())}</p>
      )}
      {SEARCH_KINDS.filter((kind) => results.byKind[kind].length > 0).map((kind) => (
        <div key={kind}>
          <h2 className={GROUP_HEADING_CLASS}>{SEARCH_HEADINGS[kind]}</h2>
          <div className="flex flex-col gap-0.5">
            {results.byKind[kind].map((hit) => (
              <ResultRow key={`${kind}:${hit.entry.href}:${hit.entry.label}`} hit={hit} selected={hit === selectedHit} onOpen={onOpen} />
            ))}
          </div>
        </div>
      ))}
      {results.ordered.length > 0 && (
        <p className="m-0 px-2.5 pt-3.5 text-xs leading-relaxed text-muted-foreground">{SEARCH_HINT}</p>
      )}
    </div>
  )
}
