'use client'

import type { CSSProperties } from 'react'

import type { MissionResponse } from '@/types/missions'

const NO_NAME = '—'
/** A long name ends in an ellipsis inside its own column. No `display`: the row hides this column on a phone. */
const ONE_LINE: CSSProperties = {
  minWidth: 0,
  overflow: 'hidden',
  textOverflow: 'ellipsis',
  whiteSpace: 'nowrap',
}

/** Who started the Mission, by name (PRD-315 2.5): a dash when the server gave no name, never the identifier. */
export function missionOwner(mission: Pick<MissionResponse, 'created_by_name'>): string {
  return mission.created_by_name?.trim() || NO_NAME
}

interface MissionOwnerProps {
  mission: Pick<MissionResponse, 'created_by_name'>
  className?: string
  style?: CSSProperties
}

/** The owner column of the Missions list and table: one line, never over the column beside it. */
export function MissionOwner({ mission, className, style }: MissionOwnerProps) {
  const name = missionOwner(mission)
  return (
    <span className={className} style={{ ...ONE_LINE, ...style }} title={name} data-testid="mission-owner">
      {name}
    </span>
  )
}
