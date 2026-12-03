'use client'

/**
 * PRD-290 §4.8 — the Roster toolbar's state, the same in both styles: the search, the chosen pill and each
 * pill's count. A chosen Needs attention whose count falls to zero hands back All, since its pill is gone.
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
  return { searchTerm, setSearchTerm, filter: effectiveFilter(chosen, counts), setFilter, counts }
}
