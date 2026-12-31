import { errorText, type ErrorText } from '@/lib/error-text'
import type { StatusVariant } from '@/components/shared'
import type { Because, RunState, WorkflowRun } from '@/types/workflows'

export const RUN_STATES: Record<RunState, { says: string; status: StatusVariant }> = {
  running: { says: 'Running', status: 'active' },
  paused: { says: 'Paused', status: 'warning' },
  finished: { says: 'Finished', status: 'success' },
  failed: { says: 'Failed', status: 'error' },
  stopped: { says: 'Stopped', status: 'neutral' },
}

/** What a wait that nobody can end says, in the list and on the run. */
/** The step of a wait that is about the engine itself: the run could not be moved, and is tried again. */
export const ENGINE = ''
export const NOBODY_CAN = 'Nobody here can end this wait as things are.'

export function sayTime(iso: string): string {
  const when = new Date(iso)
  return Number.isNaN(when.getTime()) ? iso : when.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

const UNITS: Array<[number, string]> = [[86_400, 'day'], [3_600, 'hour'], [60, 'minute']]

export function sayLength(seconds: number): string {
  const [size, name] = UNITS.find(([one]) => seconds % one === 0) ?? [1, 'second']
  const count = seconds / size
  return `${count} ${name}${count === 1 ? '' : 's'}`
}

/** A value typed in a form that can't be used. Its message is ours, and starts with the value's own name. */
export class WrongValue extends Error {}

/** What `ErrorNote` says about a call's error; nothing when it has none. */
export function failureOf(error: unknown): ErrorText | null {
  if (error == null) return null
  return error instanceof WrongValue ? { message: error.message } : errorText(error, 'That did not work.')
}

function whatStarted(because: Because): string {
  if (because.by === 'schedule') return `its schedule, for ${sayTime(because.planned)}${because.late ? ' and late' : ''}`
  return because.by === 'ticket' ? `ticket ${because.number}` : 'a signed call from another system'
}

/** Who or what started a run. One that started by itself is in the name of whoever turned that on. */
export function sayWhoStarted({ because, started_by }: Pick<WorkflowRun, 'because' | 'started_by'>): string {
  if (!because) return `Started by ${started_by}`
  return `Started by ${whatStarted(because)}, in the name of ${started_by}`
}
