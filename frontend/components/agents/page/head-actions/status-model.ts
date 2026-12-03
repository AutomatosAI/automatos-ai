/**
 * PRD-291 §4.2, D9 — the status control's two choices and what each writes, as pure functions.
 *
 * The control offers Active and Paused. The backend stores `active`, `inactive`, `training` and `paused` for an
 * agent; any stored value but `active` reads as Paused. ("Error" on the screens is worked out from why an agent
 * cannot run; nothing stores it.) Paused writes `inactive`, what today's Pause action ends on
 * (`apiClient.stopAgent`): `paused` is the status a module sets on its agents while it is off (PRD-290 D4), which
 * the update route keeps only while that module is off and refuses on any other agent, so this control never
 * writes it. An agent stored `paused` reads as the Paused choice, so choosing Paused again sends nothing; choosing
 * Active is the route's 409 while its module is off, shown as the failure. Every run path tests
 * `status == 'active'` alone, so any other stored value behaves the same.
 *
 * "Tasks in progress" is read from the board: the agent's tickets whose status is `in_progress`
 * (`GET /api/v1/tasks?agent_id=<id>&status=in_progress`, whose `total` counts them all).
 */
export type StatusChoice = 'active' | 'paused'

export const STATUS_CHOICES: readonly StatusChoice[] = ['active', 'paused']

const STORED_ACTIVE = 'active'

/** The value each choice writes to the agent's `status`. */
export const STORED_STATUS: Readonly<Record<StatusChoice, string>> = {
  active: STORED_ACTIVE,
  paused: 'inactive',
}

/** D9: the choice a stored status reads as; anything but `active` is Paused. */
export function choiceOf(storedStatus: string): StatusChoice {
  return storedStatus === STORED_ACTIVE ? 'active' : 'paused'
}

/** The board's status for a ticket an agent is working on now. */
export const IN_PROGRESS_STATUS = 'in_progress'
/** Only the count is read, so one row is enough. */
const COUNT_ONLY_LIMIT = 1

/** The board read that counts this agent's tickets in progress. */
export function tasksInProgressPath(agentId: number): string {
  const params = new URLSearchParams({ agent_id: String(agentId), status: IN_PROGRESS_STATUS, limit: String(COUNT_ONLY_LIMIT) })
  return `/api/v1/tasks?${params.toString()}`
}

/** The count from the board's answer (`{ tasks, total }`); null when the answer has no usable total. */
export function inProgressCountOf(answer: unknown): number | null {
  const total = (answer as { total?: unknown } | null | undefined)?.total
  return typeof total === 'number' && Number.isInteger(total) && total >= 0 ? total : null
}
