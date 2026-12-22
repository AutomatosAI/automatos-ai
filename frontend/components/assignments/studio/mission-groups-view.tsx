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
import { useCardState, type CardOpening, type CardsStart } from '@/components/shared/fold/use-card-state'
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

export interface MissionGroupsViewProps {
  readonly missions: readonly MissionResponse[]
  /** A search or a filter chose these Missions, so every group that holds one opens. */
  readonly narrowed: boolean
  readonly onOpen: (id: string) => void
}

export function MissionGroupsView({ missions, narrowed, onOpen }: MissionGroupsViewProps) {
  const chosen = useCardState(GROUP_LABELS, startOf, GROUPS_KEPT_AS)
  // Closing a group of matches lasts as long as the page is drawn; the person's own choice is left as it was.
  const whileNarrowed = useCardState(GROUP_LABELS, 'open')
  const groups = narrowed ? whileNarrowed : chosen
  return (
    <>
      {MISSION_GROUPS.map((group) => {
        const inGroup = missions.filter((mission) => group.states.includes(mission.state))
        if (inGroup.length === 0) return null
        return <MissionGroupSection key={group.label} group={group} missions={inGroup} onOpen={onOpen} {...groups.bind(group.label)} />
      })}
    </>
  )
}
