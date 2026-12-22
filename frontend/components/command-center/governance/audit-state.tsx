'use client'

/** PRD-313 US-305 — how the audit log is doing, in one line above it: sealed, checked, complete, held, kept for how long. */
import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { AUDIT_STATE_PATH, checkAuditLog, readAuditState, type AuditFeed, type AuditState } from '@/lib/governance/audit-state'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { when } from './audit-words'

const EVERY_MINUTE = 60_000
/** New entries are sealed each minute. Later than this, the job that does it has stopped. */
const SEALING_IS_LATE = 15 * 60_000
/** A copy to storage may be made once a day. */
const FEED_IS_LATE = 25 * 60 * 60_000

interface Said {
  readonly text: string
  readonly isWrong?: boolean
}

function sealedLine(state: AuditState, now: number): Said {
  const waitsSince = state.not_sealed_since ? now - new Date(state.not_sealed_since).getTime() : 0
  if (waitsSince > SEALING_IS_LATE) return { text: `Entries since ${when(state.not_sealed_since)} are not sealed`, isWrong: true }
  if (!state.last_seal) return { text: 'Not sealed yet' }
  return { text: `Last sealed ${when(state.last_seal.sealed_at)}${state.last_seal.signed ? '' : ', not signed'}` }
}

function checkedLine({ last_check: check }: AuditState): Said {
  if (!check) return { text: 'Not checked yet' }
  if (check.intact) {
    // Without the key nobody can tell a row from one that was changed together with its hashes.
    return { text: `Checked ${when(check.checked_at)}: ${check.signing ? 'as it was written' : 'nothing found, but there is no key to sign it'}` }
  }
  const problems = Object.values(check.problems).reduce((sum, each) => sum + each, 0)
  return { text: `Checked ${when(check.checked_at)}: ${problems} ${problems === 1 ? 'problem' : 'problems'} found`, isWrong: true }
}

function feedLine(feed: AuditFeed, now: number): Said {
  const isBehind = feed.more_since !== null && now - new Date(feed.more_since).getTime() > FEED_IS_LATE
  if (isBehind) return { text: `“${feed.name}” has not read entries since ${when(feed.more_since)}`, isWrong: true }
  return { text: `“${feed.name}” read the feed ${when(feed.read_at)}` }
}

export function auditStateLines(state: AuditState, now: number): Said[] {
  const lines = [sealedLine(state, now), checkedLine(state)]
  if (state.rows_lost > 0) {
    const entries = state.rows_lost === 1 ? '1 entry' : `${state.rows_lost} entries`
    lines.push({ text: `${entries} could not be written in the last ${state.rows_lost_days} days`, isWrong: true })
  } else {
    lines.push({ text: 'No failed writes known' })
  }
  if (state.holds > 0) lines.push({ text: state.holds === 1 ? '1 legal hold' : `${state.holds} legal holds` })
  if (state.waiting > 0) lines.push({ text: state.waiting === 1 ? '1 erasure waits' : `${state.waiting} erasures wait` })
  lines.push(...(state.feeds ?? []).map((feed) => feedLine(feed, now)))
  return [...lines, { text: `Kept ${state.retention_days} days` }]
}

export function AuditStateLine() {
  const client = useQueryClient()
  const [checking, setChecking] = useState(false)
  const { data } = useQuery({
    queryKey: [AUDIT_STATE_PATH], queryFn: readAuditState, retry: false, staleTime: 0, refetchInterval: EVERY_MINUTE,
  })
  if (!data) return null

  const check = async () => {
    setChecking(true)
    try {
      const { intact } = await checkAuditLog()
      if (intact) toast.success('The check found nothing wrong')
      else toast.error('The audit log is not as it was written. Export it, and ask whoever runs this install')
    } catch (error) {
      toast.error(themeErrorMessage(error))
    } finally {
      setChecking(false)
      await client.invalidateQueries({ queryKey: [AUDIT_STATE_PATH] })
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground" data-testid="audit-state">
      {auditStateLines(data, Date.now()).map(({ text, isWrong }, at) => (
        <span key={`${at} ${text}`} className={isWrong ? 'font-medium text-destructive' : undefined}>{text}</span>
      ))}
      <Button type="button" size="sm" variant="outline" disabled={checking} onClick={check}>
        {checking ? 'Checking…' : 'Check now'}
      </Button>
    </div>
  )
}
