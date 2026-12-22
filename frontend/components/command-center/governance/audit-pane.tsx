'use client'

/**
 * AuditPane — PRD-196 S3 (P2-15, governance I.2), PRD-313 US-301. The one place to look: a filterable, paginated
 * view of this workspace's audit log (ws-admin-gated, ctx-scoped server-side). A link to one thing's history
 * (audit-history.ts) opens it on that thing.
 */

import { useState } from 'react'
import { useSearchParams } from 'next/navigation'

import { useGovernanceAuditLog } from '@/hooks/use-governance'
import { adminOnlyLine } from './admin-only'
import { AuditFilters } from './audit-filters'
import type { AuditChoice } from './audit-filters'
import { thingOfAddress } from './audit-history'
import { AuditTable } from './audit-table'
import { dayEdge, totalWords } from './audit-words'

const PAGE = 25
const FORBIDDEN = 403
const NOTHING: Omit<AuditChoice, 'thing'> = { actionPrefix: '', actorType: '', person: null, agent: null, from: '', to: '' }

function loadErrorLine(error: unknown): string {
  const status = (error as { status?: unknown } | null)?.status
  return status === FORBIDDEN ? adminOnlyLine('The audit log') : 'Could not load the audit log.'
}

function Pages({ offset, total, onOffset }: { readonly offset: number; readonly total: number; readonly onOffset: (offset: number) => void }) {
  if (total <= PAGE) return null
  return (
    <div className="flex items-center gap-2 text-xs">
      <button type="button" className="cc-btn" disabled={offset === 0} onClick={() => onOffset(Math.max(0, offset - PAGE))}>
        Prev
      </button>
      <span className="text-muted-foreground">
        {offset + 1}–{Math.min(offset + PAGE, total)} of {totalWords(total)}
      </span>
      <button type="button" className="cc-btn" disabled={offset + PAGE >= total} onClick={() => onOffset(offset + PAGE)}>
        Next
      </button>
    </div>
  )
}

export function AuditPane() {
  const params = useSearchParams()
  const [choice, setChoice] = useState<AuditChoice>(() => ({ ...NOTHING, thing: thingOfAddress(params) }))
  const [offset, setOffset] = useState(0)

  const { data, isLoading, isError, error } = useGovernanceAuditLog({
    action_prefix: choice.actionPrefix || undefined,
    actor_type: choice.actorType || undefined,
    person: choice.person ?? undefined,
    agent: choice.agent ?? undefined,
    resource_type: choice.thing?.type,
    resource_id: choice.thing?.id,
    since: dayEdge(choice.from, 'start'),
    until: dayEdge(choice.to, 'end'),
    limit: PAGE,
    offset,
  })
  const rows = data?.rows ?? []
  const total = data?.total ?? 0

  const change = (part: Partial<AuditChoice>) => {
    setChoice((before) => ({ ...before, ...part }))
    setOffset(0)
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <AuditFilters choice={choice} onChange={change} />
        <span className="ml-auto text-xs text-muted-foreground">{totalWords(total)} total</span>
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
          onThing={(thing) => change({ thing })}
        />
      )}

      <Pages offset={offset} total={total} onOffset={setOffset} />
    </div>
  )
}
