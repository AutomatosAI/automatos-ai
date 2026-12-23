'use client'

/**
 * PRD-293 §4.5, US-303, US-307 — the list of the person's sections with "Search settings" above it. The same body is
 * drawn three ways: the 248px column on a wide screen, the switcher's panel below it, and the phone's list.
 *
 * While the box holds a query, the results replace the groups. The arrow keys move the selection, Enter opens the
 * selected result and Esc clears the search (and only then lets the switcher's panel close).
 *
 * Enter opens a result as a click on it does (./open-result.ts), so it meets every guard a click meets: with an
 * unsaved change in the open section, the leave question is asked first.
 */
import { useMemo, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { Search } from 'lucide-react'

import { Input } from '@/components/ui/input'
import type { SettingsGroupView, SettingsSectionId } from '@/lib/settings/sections'

import { openResultLikeAClick } from './open-result'
import { SearchResults } from './search-results'
import { SectionGroups } from './section-list'
import type { SectionListVariant } from './section-list'
import { SEARCH_LABEL, SECTIONS_LABEL, SETTINGS_TITLE } from './settings-copy'
import { searchSettings, settingsSearchEntries } from './settings-search'
import type { SettingsSearchResults } from './settings-search'

export interface SettingsNavBodyProps {
  readonly groups: readonly SettingsGroupView[]
  readonly openId: SettingsSectionId | null
  readonly variant: SectionListVariant
  readonly onOpen?: () => void
}

interface SearchKeys {
  readonly results: SettingsSearchResults
  readonly selected: number
  readonly select: (next: number) => void
  readonly clear: () => void
  readonly open: (href: string) => void
}

function onSearchKey(event: KeyboardEvent<HTMLInputElement>, keys: SearchKeys): void {
  const count = keys.results.ordered.length
  if (event.key === 'ArrowDown' && count > 0) {
    event.preventDefault()
    keys.select((keys.selected + 1) % count)
  } else if (event.key === 'ArrowUp' && count > 0) {
    event.preventDefault()
    keys.select((keys.selected - 1 + count) % count)
  } else if (event.key === 'Enter' && count > 0) {
    event.preventDefault()
    keys.open(keys.results.ordered[Math.min(keys.selected, count - 1)].entry.href)
  } else if (event.key === 'Escape' && event.currentTarget.value !== '') {
    event.stopPropagation()
    keys.clear()
  }
}

function SearchBox({ value, onChange, onKeyDown }: {
  readonly value: string
  readonly onChange: (next: string) => void
  readonly onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void
}) {
  return (
    <div className="relative px-0.5 pb-1">
      <Search className="pointer-events-none z-10 absolute left-3 top-2.5 h-[15px] w-[15px] text-muted-foreground" aria-hidden="true" />
      <Input
        type="search"
        aria-label={SEARCH_LABEL}
        placeholder={SEARCH_LABEL}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
        className="h-9 rounded-lg pl-8 text-[13.5px]"
        data-testid="settings-search"
      />
    </div>
  )
}

export function SettingsNavBody({ groups, openId, variant, onOpen }: SettingsNavBodyProps) {
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState(0)
  const resultsRef = useRef<HTMLDivElement>(null)
  const entries = useMemo(() => settingsSearchEntries(groups), [groups])
  const results = useMemo(() => searchSettings(entries, query), [entries, query])
  const keys: SearchKeys = {
    results,
    selected,
    select: setSelected,
    clear: () => setQuery(''),
    open: (href) => openResultLikeAClick(resultsRef.current, href),
  }
  const change = (next: string) => {
    setQuery(next)
    setSelected(0)
  }
  return (
    <>
      <SearchBox value={query} onChange={change} onKeyDown={(event) => onSearchKey(event, keys)} />
      {query.trim() ? (
        <div ref={resultsRef}>
          <SearchResults query={query} results={results} selected={selected} onOpen={onOpen} />
        </div>
      ) : (
        <SectionGroups groups={groups} openId={openId} variant={variant} onOpen={onOpen} />
      )}
    </>
  )
}

/** The list's column on a wide screen: 248px, "Settings" above the search box. */
export function SettingsSectionNav({ groups, openId, className }: {
  readonly groups: readonly SettingsGroupView[]
  readonly openId: SettingsSectionId | null
  readonly className?: string
}) {
  return (
    <nav
      aria-label={SECTIONS_LABEL}
      data-testid="settings-section-nav"
      className={`w-[248px] shrink-0 flex-col gap-1.5 overflow-y-auto border-r border-border bg-background px-3 pb-6 pt-[22px] ${className ?? ''}`}
    >
      <p className="m-0 px-2.5 pb-2 font-serif text-xl font-medium text-foreground">{SETTINGS_TITLE}</p>
      <SettingsNavBody groups={groups} openId={openId} variant="wide" />
    </nav>
  )
}
