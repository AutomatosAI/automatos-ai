/** What a review came to, in words for someone who does not read code. */
import type { PdlcApp } from '@/lib/api/pdlc'
import type { PdlcReviewRunSummary } from '@/lib/api/pdlc-reviews'
import { formatUtcTimestamp } from './pdlc-change-proof-helpers'

type Run = Pick<PdlcReviewRunSummary, 'state' | 'blocking' | 'findings_count'>

const things = (count: number): string => (count === 1 ? '1 thing' : `${count} things`)

function finishedWords({ blocking, findings_count: found }: Run): string {
  if (found === 0) {
    return blocking ? 'It says something must be fixed first, but lists nothing' : 'Nothing that must be fixed'
  }
  if (!blocking) return `Found ${things(found)}, nothing that must be fixed first`
  return found === 1 ? 'Found 1 thing, and it must be fixed first' : `Found ${things(found)}, at least 1 must be fixed first`
}

/** `state` is the run's own: running, paused, finished, failed or stopped. */
export function reviewResult(run: Run): string {
  const flagged = run.blocking ? '. It had already found something that must be fixed first' : ''
  switch (run.state) {
    case 'finished':
      return finishedWords(run)
    case 'running':
    case 'queued':
      return `Still running${flagged}`
    case 'paused':
      return `Waiting, so it has not finished${flagged}`
    case 'failed':
      return `It did not finish${flagged}`
    case 'stopped':
      return `It was stopped before it finished${flagged}`
    default:
      return 'We could not tell what came of it'
  }
}

export function reviewWhen({ started_at: started, ended_at: ended }: Pick<PdlcReviewRunSummary, 'started_at' | 'ended_at'>): string {
  if (ended) return `Ended ${formatUtcTimestamp(ended)}`
  if (started) return `Started ${formatUtcTimestamp(started)}`
  return 'When it ran is not recorded'
}

/** The app is named when only one of them is kept where the change is. Apps are on GitHub: one elsewhere only shares the name. */
export function reviewName(run: Pick<PdlcReviewRunSummary, 'repo' | 'pull' | 'forge'>, apps: readonly PdlcApp[]): string {
  const change = run.pull !== null ? `Change ${run.pull}` : 'A change'
  if (!run.repo) return `${change}, and we do not know to which app`
  const here = (run.forge ?? 'github') !== 'github' ? [] : apps.filter((app) => app.repository?.toLowerCase() === run.repo?.toLowerCase())
  return here.length === 1 ? `${change} to ${here[0].name}` : `${change} in ${run.repo}`
}

const SEVERITY_WORDS: Readonly<Record<string, string>> = {
  blocker: 'Very serious',
  major: 'Serious',
  minor: 'Small',
  nit: 'Very small',
}

export function severityWords(severity: string): string {
  return SEVERITY_WORDS[severity.toLowerCase()] ?? severity
}

export function nothingListed(state: string): string {
  if (state === 'finished') return 'The review listed nothing.'
  if (state === 'running' || state === 'paused' || state === 'queued') return 'Nothing is listed yet.'
  return 'Nothing was listed.'
}
