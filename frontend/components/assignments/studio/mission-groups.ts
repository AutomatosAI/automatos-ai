/**
 * The status groups of the Studio Missions list, in the order they are drawn.
 *
 * PRD-315 2.6: Paused is a group of its own, right after Running. A paused Mission is not running, however long
 * ago it stopped, and it waits for somebody to resume it.
 */
import type { RunState } from '@/types/missions'

export interface MissionGroup {
  readonly label: string
  readonly states: readonly RunState[]
  /** The colour of the dot beside the group's name. */
  readonly pip: string
  /** Nothing in it waits for anybody, so the group starts closed (PRD-315 6.8). */
  readonly finished?: boolean
}

export const MISSION_GROUPS: readonly MissionGroup[] = [
  { label: 'Needs your call', states: ['awaiting_approval', 'awaiting_human'], pip: 'hsl(38 78% 50%)' },
  { label: 'Running', states: ['running', 'planning', 'replanning', 'verifying'], pip: 'hsl(var(--foreground))' },
  { label: 'Paused', states: ['paused'], pip: 'hsl(var(--info))' },
  { label: 'Drafts', states: ['pending'], pip: 'hsl(var(--muted-foreground))' },
  { label: 'Failed', states: ['failed'], pip: 'hsl(var(--accent))' },
  { label: 'Completed', states: ['completed'], pip: 'hsl(82 50% 22%)', finished: true },
  { label: 'Cancelled', states: ['cancelled'], pip: 'hsl(40 30% 70%)', finished: true },
]
