'use client'

/** PRD-196 S3, PRD-313 US-301 — what the audit log is narrowed to: action, actor, person, agent, dates, one thing. */
import { X } from 'lucide-react'

import { useAuditWho } from '@/hooks/use-governance'
import type { AuditNamed } from '@/lib/api-client'
import type { AuditThing } from './audit-history'
import { ACTION_PREFIXES, ACTOR_TYPES, resourceWords } from './audit-words'

export interface AuditChoice {
  readonly actionPrefix: string
  readonly actorType: string
  readonly person: number | null
  readonly agent: number | null
  readonly from: string
  readonly to: string
  readonly thing: AuditThing | null
}

interface AuditFiltersProps {
  readonly choice: AuditChoice
  readonly onChange: (change: Partial<AuditChoice>) => void
}

const FIELD = 'rounded border border-border bg-background px-2 py-1 text-xs'

interface PickProps {
  readonly label: string
  readonly value: string
  readonly options: readonly { readonly value: string; readonly label: string }[]
  readonly onPick: (value: string) => void
}

function Pick({ label, value, options, onPick }: PickProps) {
  return (
    <select aria-label={label} value={value} onChange={(e) => onPick(e.target.value)} className={FIELD}>
      {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  )
}

/** The names to pick from. One that was picked from a row, and that is not offered, is still shown. */
function named(all: string, names: readonly AuditNamed[], picked: number | null) {
  const offered = names.map((each) => ({ value: String(each.id), label: each.name }))
  const missing = picked !== null && !names.some((each) => each.id === picked)
  return [{ value: '', label: all }, ...offered, ...(missing ? [{ value: String(picked), label: `Number ${picked}` }] : [])]
}

const idOf = (value: string): number | null => (value ? Number(value) : null)

export function AuditFilters({ choice, onChange }: AuditFiltersProps) {
  const { data: who } = useAuditWho()
  const { thing } = choice
  return (
    <>
      <Pick label="Filter by action" value={choice.actionPrefix} options={ACTION_PREFIXES} onPick={(v) => onChange({ actionPrefix: v })} />
      <Pick label="Filter by actor type" value={choice.actorType} options={ACTOR_TYPES} onPick={(v) => onChange({ actorType: v })} />
      <Pick label="Filter by person" value={String(choice.person ?? '')} options={named('Any person', who?.people ?? [], choice.person)}
        onPick={(v) => onChange({ person: idOf(v) })} />
      <Pick label="Filter by agent" value={String(choice.agent ?? '')} options={named('Any agent', who?.agents ?? [], choice.agent)}
        onPick={(v) => onChange({ agent: idOf(v) })} />
      <input type="date" aria-label="From" value={choice.from} max={choice.to || undefined} className={FIELD}
        onChange={(e) => onChange({ from: e.target.value })} />
      <input type="date" aria-label="To" value={choice.to} min={choice.from || undefined} className={FIELD}
        onChange={(e) => onChange({ to: e.target.value })} />
      {thing && (
        <button type="button" className={`${FIELD} inline-flex items-center gap-1`} onClick={() => onChange({ thing: null })}
          aria-label="Show everything, not only this history" data-testid="audit-thing">
          History of {resourceWords({ resource_name: thing.name, resource_type: thing.type, resource_id: thing.id })}
          <X className="h-3 w-3" aria-hidden="true" />
        </button>
      )}
    </>
  )
}
