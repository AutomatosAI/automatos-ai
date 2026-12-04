'use client'

/**
 * PRD-292 §4.7 (US-204, D7) — the Studio Command Center's lede, the line under the title.
 *
 * - One number for "working" in both branches: the stats' `working_now`, the WORKING card's number. (The quiet
 *   branch said `agents_active`, so "A quiet hour. 4 agents working" could sit beside a WORKING of 0.)
 * - "need your eyes" is the Needs-you total (PRD-252 R5), the number Summary's count shows.
 * - It says "A quiet hour" only when both reads came back and say so: nothing working and nothing waiting. While the
 *   stats load it says it is reading; when they failed it says the numbers could not be loaded.
 * - No "Streaming live; switch tabs to drill in": only the board is pushed live, the rest polls.
 */
import type { ActivityStats } from '@/hooks/use-activity-api'
import { useActivityStats } from '@/hooks/use-activity-api'
import { useNeedsYou, type NeedsYou } from '@/hooks/use-needs-you'

export const LEDE_LOADING = 'Reading what your workforce is doing…'
export const LEDE_FAILED = 'The numbers could not be loaded. Refresh to try again.'

/** What a react-query read says, as far as the lede needs it. */
interface Read<T> {
  readonly data?: T
  readonly isError?: boolean
}

export type LedeState = 'loading' | 'failed' | 'quiet' | 'busy'

/** Which lede the reads call for. A read failed only when it has nothing to show. */
export function ledeState(stats: Read<ActivityStats>, needsYou: Read<NeedsYou>): LedeState {
  if (!stats.data) return stats.isError ? 'failed' : 'loading'
  const nothingWaiting = needsYou.data !== undefined && needsYou.data.total === 0
  return stats.data.working_now === 0 && nothingWaiting ? 'quiet' : 'busy'
}

function plural(n: number, one: string, many: string): string {
  return n === 1 ? one : many
}

function BusyLede({ working, queue, attn }: { working: number; queue: number; attn: number }) {
  return (
    <>
      <span className="num">{working}</span> {plural(working, 'agent', 'agents')} working,{' '}
      <span className="num">{queue}</span> in queue
      {attn > 0 && (
        <>
          ,{' '}
          <span style={{ color: 'hsl(var(--accent))' }}>
            <span className="num">{attn}</span> {plural(attn, 'needs', 'need')} your eyes
          </span>
        </>
      )}
      .
    </>
  )
}

function QuietLede({ working, queue }: { working: number; queue: number }) {
  return (
    <>
      A quiet hour. <span className="num">{working}</span> {plural(working, 'agent', 'agents')} working,{' '}
      <span className="num">{queue}</span> in queue. Routines keep the lights on while you focus on something else.
    </>
  )
}

/** The lede for the page's period. */
export function CommandCenterLede({ period }: { period: string }) {
  const stats = useActivityStats(period)
  const needsYou = useNeedsYou()
  const state = ledeState(stats, needsYou)

  if (state === 'loading') return <p className="cc-sub">{LEDE_LOADING}</p>
  if (state === 'failed') return <p className="cc-sub" role="status">{LEDE_FAILED}</p>

  const working = stats.data?.working_now ?? 0
  const queue = stats.data?.tasks_in_queue ?? 0
  return (
    <p className="cc-sub">
      {state === 'quiet' ? (
        <QuietLede working={working} queue={queue} />
      ) : (
        <BusyLede working={working} queue={queue} attn={needsYou.data?.total ?? 0} />
      )}
    </p>
  )
}
