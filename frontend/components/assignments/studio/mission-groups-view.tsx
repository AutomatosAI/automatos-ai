'use client'

/**
 * PRD-315 6.8 — the Missions list by status. Each group opens and closes from its heading, which says how many it
 * holds. Finished work (Completed, Cancelled) starts closed, everything else open, and this browser remembers what
 * the person chose. A search or a filter opens every group it finds something in, on top of that choice. A long
 * group shows its first rows, then "Show more".
 */
import { useId } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import { useCardState, type CardOpening, type CardsStart, type CardState } from '@/components/shared/fold/use-card-state'
import { needsYouFirst } from '@/lib/proactive/row-status'
import { cn } from '@/lib/utils'
import type { MissionResponse } from '@/types/missions'

import { MISSION_GROUPS, type MissionGroup } from './mission-groups'
import { MissionRow } from './mission-row'

/** The rows a group shows first, and how many each "Show more" adds. */
const GROUP_ROWS = 10
const GROUPS_KEPT_AS = 'assignments.missions'
const GROUP_LABELS = MISSION_GROUPS.map((group) => group.label)
const FINISHED = new Set(MISSION_GROUPS.filter((group) => group.finished).map((group) => group.label))
const startOf = (label: string): CardsStart => (FINISHED.has(label) ? 'closed' : 'open')

interface MissionGroupSectionProps extends CardOpening {
  readonly group: MissionGroup
  readonly missions: readonly MissionResponse[]
  readonly onOpen: (id: string) => void
}

function MissionGroupSection({ group, missions, open, onOpenChange, onOpen }: MissionGroupSectionProps) {
  const rowsId = useId()
  // PRD-268 US-W04: in each group, the Missions that need the person come first.
  const rows = useFirstRows(needsYouFirst(missions), GROUP_ROWS)
  const Chevron = open ? ChevronDown : ChevronRight
  return (
    <section>
      <h2 className="status-head">
        <button
          type="button"
          aria-expanded={open}
          aria-controls={rowsId}
          onClick={() => onOpenChange(!open)}
          className={cn('flex w-full items-center gap-2.5 rounded-sm text-left', FOCUS_RING, TOUCH_TARGET)}
        >
          <Chevron className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span className="pip" style={{ background: group.pip }} />
          <span className="l">{group.label}</span>{' '}
          <span className="ct">· {missions.length}</span>
        </button>
      </h2>
      <div id={rowsId} hidden={!open}>
        {open && (
          <>
            <div className="pg-panel" style={{ padding: 0, marginBottom: 6 }}>
              {rows.shown.map((mission) => <MissionRow key={mission.id} mission={mission} onOpen={onOpen} />)}
            </div>
            <ShowMore list={rows} testId="missions-more" />
          </>
        )}
      </div>
    </section>
  )
}

interface GroupsProps {
  readonly missions: readonly MissionResponse[]
  readonly onOpen: (id: string) => void
}

function Groups({ missions, onOpen, opening }: GroupsProps & { readonly opening: CardState }) {
  return (
    <>
      {MISSION_GROUPS.map((group) => {
        const inGroup = missions.filter((mission) => group.states.includes(mission.state))
        if (inGroup.length === 0) return null
        return <MissionGroupSection key={group.label} group={group} missions={inGroup} onOpen={onOpen} {...opening.bind(group.label)} />
      })}
    </>
  )
}

/** The whole list: each group as this person left it. */
function ChosenGroups(props: GroupsProps) {
  return <Groups {...props} opening={useCardState(GROUP_LABELS, startOf, GROUPS_KEPT_AS)} />
}

/** What one search or filter found: every group open, and one closed stays closed only while that search stands. */
function FoundGroups(props: GroupsProps) {
  return <Groups {...props} opening={useCardState(GROUP_LABELS, 'open')} />
}

export interface MissionGroupsViewProps extends GroupsProps {
  /**
   * What chose these Missions, the filter and the search as one text; null for the whole list. Every group that
   * holds a match opens, again for each new search, so a match is never behind a group closed for an earlier one.
   */
  readonly narrowedBy: string | null
}

export function MissionGroupsView({ narrowedBy, ...list }: MissionGroupsViewProps) {
  return narrowedBy === null ? <ChosenGroups {...list} /> : <FoundGroups key={narrowedBy} {...list} />
}
