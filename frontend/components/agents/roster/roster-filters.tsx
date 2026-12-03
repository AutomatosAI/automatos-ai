'use client'

/**
 * PRD-291 §4.8 — the Roster's status pills in each style: All, Active, Paused, and Needs attention, which is
 * drawn only while its count is above zero. Studio's pills carry their counts and sit beside Grid or List;
 * Classic's buttons sit beside the search, and Needs attention carries its count.
 */
import { LayoutGrid, List } from 'lucide-react'

import { Button } from '@/components/ui/button'
import type { ViewMode } from '@/hooks/use-view-mode'
import { FILTER_LABELS, GRID, GRID_VIEW, LIST, LIST_VIEW, STATUS_GROUP, VIEW_GROUP } from './roster-copy'
import { ROSTER_FILTERS, filterOffered } from './roster-model'
import type { RosterCounts, RosterFilter } from './roster-model'

const SEG_ICON = { width: 11, height: 11 } as const

export interface RosterFiltersProps {
  readonly counts: RosterCounts
  /** The pill in force (`effectiveFilter`). */
  readonly value: RosterFilter
  readonly onChange: (filter: RosterFilter) => void
}

function offered(counts: RosterCounts): RosterFilter[] {
  return ROSTER_FILTERS.filter((filter) => filterOffered(filter, counts))
}

export function StudioRosterFilters({ counts, value, onChange }: RosterFiltersProps) {
  return (
    <div style={{ display: 'inline-flex', gap: 4, flexWrap: 'wrap' }} role="group" aria-label={STATUS_GROUP}>
      {offered(counts).map((filter) => (
        <button
          key={filter}
          type="button"
          className={`cc-filter-pill${value === filter ? ' on' : ''}`}
          aria-pressed={value === filter}
          data-filter={filter}
          onClick={() => onChange(filter)}
        >
          {FILTER_LABELS[filter]}
          <span className="ct">{counts[filter]}</span>
        </button>
      ))}
    </div>
  )
}

export function StudioViewToggle({ value, onChange }: { readonly value: ViewMode; readonly onChange: (mode: ViewMode) => void }) {
  return (
    <div className="cc-seg" role="group" aria-label={VIEW_GROUP}>
      <button type="button" className={value === 'grid' ? 'on' : ''} onClick={() => onChange('grid')} aria-label={GRID_VIEW}>
        <LayoutGrid style={SEG_ICON} aria-hidden="true" /> {GRID}
      </button>
      <button type="button" className={value === 'list' ? 'on' : ''} onClick={() => onChange('list')} aria-label={LIST_VIEW}>
        <List style={SEG_ICON} aria-hidden="true" /> {LIST}
      </button>
    </div>
  )
}

export function ClassicRosterFilters({ counts, value, onChange }: RosterFiltersProps) {
  return (
    <div className="flex flex-wrap gap-2" role="group" aria-label={STATUS_GROUP}>
      {offered(counts).map((filter) => (
        <Button
          key={filter}
          variant={value === filter ? 'default' : 'outline'}
          size="sm"
          aria-pressed={value === filter}
          data-filter={filter}
          onClick={() => onChange(filter)}
        >
          {FILTER_LABELS[filter]}
          {filter === 'attention' && <span className="ml-1.5 font-mono text-xs">{counts.attention}</span>}
        </Button>
      ))}
    </div>
  )
}
