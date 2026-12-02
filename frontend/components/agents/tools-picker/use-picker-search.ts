'use client'

/**
 * PRD-286 Wave 3 — "Search apps to connect" in the agent Tools tab. Once two letters are typed it
 * asks the catalogue (debounced; `exclude_connected=true`; a page of eight) and lists the matches
 * the tab does not already list. One letter asks nothing.
 *
 * "Too short" is decided from the text as typed, so the hint never lags behind the typing. While
 * the typed text is long enough but the debounced search has not caught up, the state is
 * `searching`: no hint, and no matches left over from an earlier term.
 */
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'

import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { CATALOGUE_KEY, fetchCataloguePage } from '@/hooks/use-tools-api'
import { useAuth } from '@/lib/auth-hooks'
import { listedPickerApp } from './agent-tool'
import type { PickerApp } from './agent-tool'

export const MIN_SEARCH_LENGTH = 2
export const SEARCH_PAGE_SIZE = 8
export const SEARCH_DEBOUNCE_MS = 300
const SEARCH_STALE_MS = 60 * 1000

/** What shows under the search box: nothing, the hint, searching, a failure, no matches, or the matches. */
export type SearchState = 'empty' | 'hint' | 'searching' | 'failed' | 'none' | 'matches'

export interface PickerSearch {
  readonly search: string
  readonly setSearch: (value: string) => void
  readonly state: SearchState
  /** The matches for the text as typed; empty in every state but `matches`. */
  readonly matches: readonly PickerApp[]
}

interface SearchFacts {
  /** The text as typed, trimmed. */
  readonly typed: string
  /** The term the catalogue was last asked for (the typed text, debounced). */
  readonly term: string
  readonly failed: boolean
  readonly fetching: boolean
  readonly matchCount: number
}

export function searchStateOf({ typed, term, failed, fetching, matchCount }: SearchFacts): SearchState {
  if (!typed) return 'empty'
  if (typed.length < MIN_SEARCH_LENGTH) return 'hint'
  if (term !== typed) return 'searching'
  if (failed) return 'failed'
  if (matchCount > 0) return 'matches'
  return fetching ? 'searching' : 'none'
}

export function usePickerSearch(listedNames: ReadonlySet<string>): PickerSearch {
  const { isLoaded, isSignedIn } = useAuth()
  const [search, setSearch] = useState('')
  const typed = search.trim()
  const term = useDebouncedValue(typed, SEARCH_DEBOUNCE_MS)
  const query = useQuery({
    queryKey: [...CATALOGUE_KEY, 'agent-picker', term],
    queryFn: () => fetchCataloguePage({ search: term, category: null }, 0, SEARCH_PAGE_SIZE),
    enabled: term.length >= MIN_SEARCH_LENGTH && isLoaded && isSignedIn,
    staleTime: SEARCH_STALE_MS,
    retry: false,
    refetchOnWindowFocus: false,
  })
  const apps = query.data?.apps
  const found = useMemo(
    () => (apps ?? []).map(listedPickerApp).filter((app) => !listedNames.has(app.name.toUpperCase())),
    [apps, listedNames],
  )
  const state = searchStateOf({
    typed, term, failed: query.isError, fetching: query.isFetching, matchCount: found.length,
  })
  return { search, setSearch, state, matches: state === 'matches' ? found : [] }
}
