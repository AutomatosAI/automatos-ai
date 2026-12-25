/**
 * What a click on a calendar event can do — one pure function so the menu
 * wiring in CalendarTab stays thin and the rules are unit-testable.
 *
 * Every action rides an endpoint or route that already exists:
 *   routine   → the agent page, or pause the heartbeat (PATCH /api/heartbeat/{agent}/toggle)
 *   task      → pause (resume, when paused) / cancel the scheduled task (PATCH /api/v1/scheduled-tasks/{id}/status);
 *               one that was skipped is over, so it can only be taken off the calendar (the same cancel)
 *   recipe    → the playbook in the Assignments hub
 *   mission   → the mission page
 *   task_due  → the board, with the card opened (?task_id=)
 *   social    → the post in the Socials tab (the Queue while it waits for approval), or move it
 *               (PUT /api/socials/posts/{id}/slot: the slot moves, an approval stands)
 */

import type { ScheduleItem } from '@/hooks/use-activity-api'
import type { ScheduledTaskStatus } from '@/hooks/use-scheduled-tasks-api'
import { agentHref as agentPageHref } from '@/lib/agents/agent-address'
import { missionHref, ticketHref } from '@/lib/ticket-links'
import { sectionHref } from '@/lib/command-center/sections'
import { WAITS_FOR_APPROVAL } from './calendar-social'

export interface EventAction {
  label: string
  run: () => void
  tone?: 'default' | 'danger'
}

export interface EventActionDeps {
  navigate: (href: string) => void
  pauseRoutine: (agentId: number) => void
  setScheduledTaskStatus: (taskId: number, status: ScheduledTaskStatus) => void
  /** social: open the reschedule dialog for the post (PRD-251 US-307) */
  rescheduleSocialPost: (item: ScheduleItem) => void
}

/** Deadline items (mission / board-task SLA) are due times, not runs. */
export function isDeadlineItem(item: Pick<ScheduleItem, 'type'>): boolean {
  return item.type === 'mission' || item.type === 'task_due'
}

type Stoppable = Pick<ScheduleItem, 'type' | 'paused' | 'schedule_state'>

/** Whether an item is a one-off scheduled task that was skipped when it was due: it will not run. */
function wasSkipped(item: Stoppable): boolean {
  return item.type === 'task' && item.schedule_state === 'skipped'
}

/** Why a skipped task did not run, for its menu; undefined for any other item. */
export function skippedNote(item: Stoppable & Pick<ScheduleItem, 'schedule_note'>): string | undefined {
  return (wasSkipped(item) && item.schedule_note) || undefined
}

/**
 * The word for an item that stays on the calendar, greyed, and will not run: a scheduled task the user paused
 * (PRD-266 D27) or that was skipped, or a Playbook whose timer is held or unpaid (PRD-319 US-105). Null for one
 * that will run.
 */
export function stoppedWord(item: Stoppable): 'Paused' | 'Skipped' | 'Held' | 'Unpaid' | null {
  if (wasSkipped(item)) return 'Skipped'
  if (item.type === 'task') return item.paused === true ? 'Paused' : null
  if (item.schedule_state === 'held') return 'Held'
  return item.schedule_state === 'unpaid' ? 'Unpaid' : null
}

/** Whether an item is greyed as one that will not run. */
export function isPausedItem(item: Stoppable): boolean {
  return stoppedWord(item) !== null
}

/**
 * What runs from `from` (milliseconds) on, soonest first: a paused task never runs, and an item with no time has no
 * place in the order. A skipped task keeps its place: its time is past, and Next up says it was missed. The
 * Calendar's Next up and the Schedule widget's Upcoming both read it (PRD-315 2.4), so they name the same item first.
 */
export function soonestFirst(items: readonly ScheduleItem[], from: number): ScheduleItem[] {
  const at = (item: ScheduleItem) => (item.next_run_at ? new Date(item.next_run_at).getTime() : Number.NaN)
  return items.filter((item) => (wasSkipped(item) || !isPausedItem(item)) && at(item) >= from).sort((a, b) => at(a) - at(b))
}

export function agentHref(agentId: number): string {
  return agentPageHref(agentId)
}

export function playbookHref(playbookId: number): string {
  return `/assignments?tab=playbooks&id=${playbookId}`
}

/** The post in Socials: in the Queue while it waits for approval (where it is approved), else its own page. */
export function socialPostHref(postId: string, status?: string): string {
  const view = status === WAITS_FOR_APPROVAL ? '&view=queue' : ''
  return `/deliverables?tab=socials${view}&post=${encodeURIComponent(postId)}`
}

const ACTIVITY_FALLBACK_HREF = sectionHref('activity')

type KindActions = (item: ScheduleItem, deps: EventActionDeps, openAgent: EventAction | null) => EventAction[]

const routineActions: KindActions = (item, deps, openAgent) => {
  const agentId = item.agent_id
  const pause = agentId != null ? [{ label: 'Pause routine', run: () => deps.pauseRoutine(agentId) }] : []
  return [...(openAgent ? [openAgent] : []), ...pause]
}

/** A paused task offers Resume where an active one offers Pause; both can be cancelled. */
function taskStatusActions(taskId: number, paused: boolean, deps: EventActionDeps): EventAction[] {
  const toggle: EventAction = paused
    ? { label: 'Resume', run: () => deps.setScheduledTaskStatus(taskId, 'active') }
    : { label: 'Pause', run: () => deps.setScheduledTaskStatus(taskId, 'paused') }
  return [toggle, { label: 'Cancel', tone: 'danger', run: () => deps.setScheduledTaskStatus(taskId, 'cancelled') }]
}

/** A skipped task has nothing left to pause or resume; cancelling it takes it off the calendar. */
function skippedActions(taskId: number, deps: EventActionDeps): EventAction[] {
  return [{ label: 'Remove from calendar', tone: 'danger', run: () => deps.setScheduledTaskStatus(taskId, 'cancelled') }]
}

const taskActions: KindActions = (item, deps, openAgent) => {
  const taskId = item.scheduled_task_id
  const open = openAgent ? [openAgent] : []
  if (taskId == null) return open
  const own = wasSkipped(item) ? skippedActions(taskId, deps) : taskStatusActions(taskId, isPausedItem(item), deps)
  return [...own, ...open]
}

const recipeActions: KindActions = (item, deps) => {
  const playbookId = item.playbook_id
  return playbookId != null ? [{ label: 'Open playbook', run: () => deps.navigate(playbookHref(playbookId)) }] : []
}

const missionActions: KindActions = (item, deps) => {
  const missionId = item.mission_id
  return missionId != null ? [{ label: 'Open mission', run: () => deps.navigate(missionHref(missionId)) }] : []
}

const taskDueActions: KindActions = (item, deps, openAgent) => {
  const boardTaskId = item.board_task_id
  const open = boardTaskId != null ? [{ label: 'Open on board', run: () => deps.navigate(ticketHref(boardTaskId)) }] : []
  return [...open, ...(openAgent ? [openAgent] : [])]
}

const socialActions: KindActions = (item, deps) => {
  const postId = item.post_id
  if (!postId) return []
  return [
    { label: 'Open post', run: () => deps.navigate(socialPostHref(postId, item.status)) },
    { label: 'Reschedule…', run: () => deps.rescheduleSocialPost(item) },
  ]
}

/** Each kind's own actions: one small builder per kind. */
function kindActions(item: ScheduleItem, deps: EventActionDeps, openAgent: EventAction | null): EventAction[] {
  switch (item.type) {
    case 'routine':
      return routineActions(item, deps, openAgent)
    case 'task':
      return taskActions(item, deps, openAgent)
    case 'recipe':
      return recipeActions(item, deps, openAgent)
    case 'mission':
      return missionActions(item, deps, openAgent)
    case 'task_due':
      return taskDueActions(item, deps, openAgent)
    case 'social':
      return socialActions(item, deps, openAgent)
    default:
      return []
  }
}

export function buildEventActions(item: ScheduleItem, deps: EventActionDeps): EventAction[] {
  const agentId = item.agent_id
  const openAgent: EventAction | null =
    agentId != null ? { label: 'Open agent', run: () => deps.navigate(agentHref(agentId)) } : null
  const actions = kindActions(item, deps, openAgent)
  return actions.length > 0 ? actions : [{ label: 'Open activity', run: () => deps.navigate(ACTIVITY_FALLBACK_HREF) }]
}
