'use client'

/**
 * AuditPane — PRD-196 S3 (P2-15, governance I.2), PRD-313 US-301. The one place to look: a filterable, paginated
 * view of this workspace's audit log (ws-admin-gated, ctx-scoped server-side). Whose history it shows is in the
 * address (audit-history.ts); the other filters are the pane's own.
 */

import { useEffect, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { useGovernanceAuditLog } from '@/hooks/use-governance'
import { adminOnlyLine } from './admin-only'
import { AuditExport } from './audit-export'
import { AuditFilters } from './audit-filters'
import type { AuditChoice } from './audit-filters'
import { auditHref, thingOfAddress } from './audit-history'
import { AuditStateLine } from './audit-state'
import { AuditTable } from './audit-table'
import { dayEdge, erasedBesideLine, hasMore, kindWords, resourceWords, totalWords } from './audit-words'

const PAGE = 25
const FORBIDDEN = 403
const NOTHING: AuditChoice = { actionPrefix: '', actorType: '', person: null, agent: null, from: '', to: '' }

function loadErrorLine(error: unknown): string {
  const status = (error as { status?: unknown } | null)?.status
  return status === FORBIDDEN ? adminOnlyLine('The audit log') : 'Could not load the audit log.'
}

interface PagesProps {
  readonly offset: number
  readonly shown: number
  readonly total: number
  readonly onOffset: (offset: number) => void
}

function Pages({ offset, shown, total, onOffset }: PagesProps) {
  if (total <= PAGE) return null
  return (
    <div className="flex items-center gap-2 text-xs">
      <Button type="button" size="sm" variant="outline" disabled={offset === 0} onClick={() => onOffset(Math.max(0, offset - PAGE))}>
        Prev
      </Button>
      <span className="text-muted-foreground">
        {shown ? offset + 1 : 0}–{shown ? offset + shown : 0} of {totalWords(total)}
      </span>
      <Button type="button" size="sm" variant="outline" disabled={!hasMore(offset, shown, PAGE, total)} onClick={() => onOffset(offset + PAGE)}>
        Next
      </Button>
    </div>
  )
}

export function AuditPane() {
  const router = useRouter()
  const thing = thingOfAddress(useSearchParams())
  const [choice, setChoice] = useState<AuditChoice>(NOTHING)
  const [offset, setOffset] = useState(0)
  useEffect(() => setOffset(0), [thing?.type, thing?.id])

  const { data, isLoading, isError, error } = useGovernanceAuditLog({
    action_prefix: choice.actionPrefix || undefined,
    actor_type: choice.actorType || undefined,
    person: choice.person ?? undefined,
    agent: choice.agent ?? undefined,
    resource_type: thing?.type,
    resource_id: thing?.id,
    since: dayEdge(choice.from, 'start'),
    until: dayEdge(choice.to, 'end'),
    limit: PAGE,
    offset,
  })
  const rows = data?.rows ?? []
  const total = data?.total ?? 0

  const named = thing && {
    resource_type: thing.type, resource_id: thing.id, resource_name: rows.find((row) => row.resource_name)?.resource_name ?? null,
  }
  const erasedBeside = (thing && data?.erased_beside) || 0

  const change = (part: Partial<AuditChoice>) => {
    setChoice((before) => ({ ...before, ...part }))
    setOffset(0)
  }

  return (
    <div className="flex flex-col gap-3">
      <AuditStateLine />
      <div className="flex flex-wrap items-center gap-2">
        <AuditFilters choice={choice} onChange={change} history={named && resourceWords(named)}
          onEverything={() => router.push(auditHref(null))} />
        <span className="ml-auto text-xs text-muted-foreground">{totalWords(total)} total</span>
        <AuditExport from={choice.from} to={choice.to} />
      </div>

      {isLoading ? (
        <p className="text-sm text-muted-foreground">Loading audit log…</p>
      ) : isError ? (
        <p className="text-sm text-muted-foreground">{loadErrorLine(error)}</p>
      ) : rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">No audit entries match. As people and agents act, entries appear here.</p>
      ) : (
        <AuditTable
          rows={rows}
          onPerson={(person) => change({ person })}
          onAgent={(agent) => change({ agent })}
          onThing={(next) => router.push(auditHref(next))}
        />
      )}

      {thing && erasedBeside > 0 && (
        <p className="text-xs text-muted-foreground">{erasedBesideLine(erasedBeside, kindWords(thing.type))}</p>
      )}
      <Pages offset={offset} shown={rows.length} total={total} onOffset={setOffset} />
    </div>
  )
}
