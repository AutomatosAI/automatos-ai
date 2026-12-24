/**
 * What starts a Playbook, as the library says it: its schedule in words, the event it waits for, or by hand. The
 * grid's card and the list's row both read it, so the two never say different things.
 */
import { scheduleInWords, timerLine } from '@/components/workflows/schedule-words'

import type { PlaybookLike } from './playbook-card'

export type TriggerKind = 'cron' | 'trigger' | 'manual'

export interface PlaybookTrigger {
  readonly label: string
  readonly kind: TriggerKind
}

const EVENT_TYPES: ReadonlySet<string> = new Set(['trigger', 'webhook', 'event'])

export function describeTrigger(
  playbook: Pick<PlaybookLike, 'schedule_config' | 'trigger_type' | 'schedule_state'>,
): PlaybookTrigger {
  const schedule = playbook.schedule_config ?? null
  const type = (schedule?.type || playbook.trigger_type || 'manual').toLowerCase()
  if (type === 'cron') {
    const cron = schedule?.cron_expression
    const time = cron ? scheduleInWords(cron, schedule?.timezone) : 'scheduled'
    return { label: timerLine(time, playbook.schedule_state), kind: 'cron' }
  }
  if (EVENT_TYPES.has(type)) return { label: schedule?.trigger_config?.event || 'triggered', kind: 'trigger' }
  return { label: 'manual', kind: 'manual' }
}
