'use client'

/**
 * PRD-313 US-303 — legal holds, the erasures that wait for them, and how long the audit log is kept. Each change asks
 * a hosted person to confirm that it's them (`useStepUp`).
 */
import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import {
  LEGAL_HOLDS_PATH, liftLegalHold, placeLegalHold, readLegalHolds, setAuditRetention,
  type AuditRetention, type LegalHold, type WaitingErasure,
} from '@/lib/governance/legal-holds'
import { themeErrorMessage, useStepUp } from '@/lib/theme-host/api'

const HEADING = 'text-xs font-semibold uppercase tracking-wide text-muted-foreground'
const FIELD = 'min-w-[min(100%,14rem)] flex-1 rounded border border-border bg-background px-2 py-1 text-sm'
const SHORTEST_REASON = 3
/** What waited is erased just after its hold is lifted. */
const WHILE_SOMETHING_WAITS = 5_000

function day(iso: string): string {
  return new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
}

/** Sends one change, says how it went, and reads the holds again. */
function useChange() {
  const client = useQueryClient()
  const [working, setWorking] = useState(false)
  const run = async (change: () => Promise<unknown>, done: string): Promise<boolean> => {
    setWorking(true)
    try {
      await change()
      toast.success(done)
      await client.invalidateQueries({ queryKey: [LEGAL_HOLDS_PATH] })
      return true
    } catch (error) {
      toast.error(themeErrorMessage(error))
      return false
    } finally {
      setWorking(false)
    }
  }
  return { working, run }
}

export function LegalHolds() {
  const { data, isError } = useQuery({
    queryKey: [LEGAL_HOLDS_PATH], queryFn: readLegalHolds, staleTime: 0,
    refetchInterval: (holds) => (holds?.waiting.length ? WHILE_SOMETHING_WAITS : false),
  })
  if (isError) return <p className="text-xs text-muted-foreground">Could not read the legal holds.</p>
  if (!data) return null
  return (
    <>
      <section className="flex flex-col gap-2">
        <h3 className={HEADING}>Legal holds</h3>
        <p className="text-xs text-muted-foreground">
          A hold keeps this workspace’s audit log, or one person’s part of it, for a legal claim. Retention, erasures and
          deleting the workspace wait until it is lifted.
        </p>
        <PlaceHold />
        {data.holds.map((hold) => <Hold key={hold.id} hold={hold} />)}
        <Waiting waiting={data.waiting} />
      </section>
      <Retention key={data.retention.own_days} retention={data.retention} />
    </>
  )
}

function PlaceHold() {
  const [person, setPerson] = useState('')
  const [reason, setReason] = useState('')
  const place = useStepUp(placeLegalHold)
  const { working, run } = useChange()

  const submit = async () => {
    const whom = person.trim()
    if (await run(() => place({ reason: reason.trim(), ...(whom ? { person: whom } : {}) }), 'The hold is in force')) {
      setPerson('')
      setReason('')
    }
  }

  return (
    <div className="flex flex-wrap gap-2">
      <input
        type="text"
        aria-label="Whom the hold covers"
        value={person}
        onChange={(e) => setPerson(e.target.value)}
        placeholder="Email or customer id; empty for the whole log"
        className={FIELD}
      />
      <input
        type="text"
        aria-label="Reason for the hold"
        value={reason}
        onChange={(e) => setReason(e.target.value)}
        placeholder="Reason, such as a claim number"
        className={FIELD}
      />
      <Button size="sm" disabled={working || reason.trim().length < SHORTEST_REASON} onClick={submit}>
        Place hold
      </Button>
    </div>
  )
}

function Hold({ hold }: { readonly hold: LegalHold }) {
  const [asked, setAsked] = useState(false)
  const lift = useStepUp(liftLegalHold)
  const { working, run } = useChange()
  const somebody = hold.by_operator ? 'Somebody' : 'Somebody who was erased since'
  const whom = hold.covers === 'workspace' ? 'The whole log' : hold.person ?? somebody

  return (
    <div className="flex items-center justify-between gap-2 rounded border border-border px-2 py-1.5 text-xs">
      <p className="min-w-0 break-words">
        <strong>{whom}</strong>
        {hold.reason && <>: {hold.reason}</>}
        <span className="text-muted-foreground">
          {' '}· {hold.by_operator && 'placed by the operator of this install '}since {day(hold.placed_at)}{hold.lifted_at && `, lifted ${day(hold.lifted_at)}`}
        </span>
      </p>
      {!hold.lifted_at && !hold.by_operator && (asked ? (
        <span className="flex shrink-0 gap-1">
          <Button size="sm" variant="destructive" disabled={working} onClick={() => run(() => lift(hold.id), 'The hold is lifted')}>
            Lift and erase what waits
          </Button>
          <Button size="sm" variant="outline" disabled={working} onClick={() => setAsked(false)}>Keep it</Button>
        </span>
      ) : (
        <Button size="sm" variant="outline" className="shrink-0" onClick={() => setAsked(true)}>Lift</Button>
      ))}
    </div>
  )
}

const WHAT_WAITS: Readonly<Record<string, string>> = {
  workspace: 'Deleting this workspace',
  subject: 'Erasing somebody',
  end_user: 'Erasing an end user',
  audit_rows: 'The rest of an erasure, in rows that a hold keeps',
}

function Waiting({ waiting }: { readonly waiting: readonly WaitingErasure[] }) {
  if (waiting.length === 0) return null
  return (
    <div className="rounded border border-border px-2 py-1.5 text-xs">
      <p className="font-medium">Waiting for a hold</p>
      <ul className="mt-0.5 text-muted-foreground">
        {waiting.map((each) => (
          <li key={`${each.reference}-${each.what}`}>
            {WHAT_WAITS[each.what] ?? 'An erasure'}, asked for on {day(each.asked_at)}.
            Reference <code className="break-all font-mono">{each.reference}</code>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Retention({ retention }: { readonly retention: AuditRetention }) {
  const { install_days: shortest, longest_days: longest, own_days: own } = retention
  const [days, setDays] = useState(String(retention.days))
  const [reason, setReason] = useState(retention.reason ?? '')
  const save = useStepUp(setAuditRetention)
  const { working, run } = useChange()
  const wanted = Number(days)
  const isAllowed = Number.isInteger(wanted) && wanted >= shortest && wanted <= longest && reason.trim().length >= SHORTEST_REASON

  return (
    <section className="flex flex-col gap-2">
      <h3 className={HEADING}>How long the audit log is kept</h3>
      <p className="text-xs text-muted-foreground">
        {retention.days} days. This install keeps every log for {shortest}; you can keep yours for longer, up to {longest},
        when you have a reason to.
      </p>
      <div className="flex flex-wrap gap-2">
        <input
          type="number"
          aria-label="Days to keep the audit log"
          min={shortest}
          max={longest}
          value={days}
          onChange={(e) => setDays(e.target.value)}
          className="w-24 rounded border border-border bg-background px-2 py-1 text-sm"
        />
        <input
          type="text"
          aria-label="Reason to keep the audit log for longer"
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          placeholder="Reason, such as the law that asks for it"
          className={FIELD}
        />
        <Button size="sm" disabled={working || !isAllowed}
          onClick={() => run(() => save({ days: wanted, reason: reason.trim() }), `The log is kept for ${wanted} days`)}>
          Save
        </Button>
        {own !== null && (
          <Button size="sm" variant="outline" disabled={working}
            onClick={() => run(() => save({ days: null }), `The log is kept for ${shortest} days`)}>
            Back to {shortest} days
          </Button>
        )}
      </div>
    </section>
  )
}
