'use client'

/**
 * PRD-291 §4.8 — the Roster toolbar's state, the same in both styles: the search, the chosen pill and each
 * pill's count. A chosen Needs attention whose count falls to zero hands back All, since its pill is gone, and
 * the pick becomes All: it does not come back when an agent later needs attention.
 */
import { useMemo, useState } from 'react'

import { effectiveFilter, rosterCounts } from './roster-model'
import type { RosterCounts, RosterEntry, RosterFilter } from './roster-model'

export interface RosterFilters {
  readonly searchTerm: string
  setSearchTerm(term: string): void
  /** The pill in force. */
  readonly filter: RosterFilter
  setFilter(filter: RosterFilter): void
  readonly counts: RosterCounts
}

export function useRosterFilters(entries: readonly RosterEntry[]): RosterFilters {
  const [searchTerm, setSearchTerm] = useState('')
  const [chosen, setFilter] = useState<RosterFilter>('all')
  const counts = useMemo(() => rosterCounts(entries), [entries])
  const filter = effectiveFilter(chosen, counts)
  // The fallen-back pick is forgotten, so a later failing agent does not bring Needs attention back by itself
  // (React's "adjust state while rendering": the hook renders again at once with the new pick)
  if (filter !== chosen) setFilter(filter)
  return { searchTerm, setSearchTerm, filter, setFilter, counts }
}
