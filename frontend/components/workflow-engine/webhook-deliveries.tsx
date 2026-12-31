'use client'

import { Fragment, useId, useState } from 'react'
import Link from 'next/link'
import { ChevronDown, ChevronRight, RefreshCw, RotateCcw } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { useReplayWebhookDelivery, useWebhookDeliveries } from '@/hooks/use-workflows-api'
import { workflowRunHref } from '@/lib/workflow-links'
import type { WebhookDelivery } from '@/types/workflows'
import { ErrorNote, type ErrorNoteText, LoadFailedNote } from '@/components/shared'
import { errorText } from '@/lib/error-text'
import { failureOf, sayTime } from './say'

const SELECT_CLS = 'h-8 rounded-md border border-input bg-background px-2 text-xs text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

const OUTCOME_OPTIONS = [
  { value: '', label: 'All outcomes' },
  { value: 'accepted', label: 'Accepted' },
  { value: 'duplicate', label: 'Duplicate' },
  { value: 'rejected_auth', label: 'Auth rejected' },
  { value: 'rejected_payload', label: 'Payload rejected' },
  { value: 'rate_limited', label: 'Rate limited' },
  { value: 'forbidden_edition', label: 'Forbidden in edition' },
  { value: 'failed_start', label: 'Start failed' },
] as const

function outcomeVariant(outcome: string): StatusVariant {
  const normalized = outcome.toLowerCase()
  if (normalized === 'accepted') return 'success'
  if (normalized === 'duplicate' || normalized === 'rate_limited') return 'warning'
  if (
    normalized === 'rejected_auth' ||
    normalized === 'rejected_payload' ||
    normalized === 'forbidden_edition' ||
    normalized === 'failed_start'
  ) {
    return 'error'
  }
  return 'neutral'
}

const WHY_NO_REPLAY: Readonly<Record<string, string>> = {
  accepted: 'Already started a run',
  duplicate: 'Same call as an earlier one',
  conflict: 'Same ID as an earlier call, but different contents',
  rejected_auth: 'Signature was wrong',
  rate_limited: 'Too many calls, not kept',
  forbidden_edition: 'Not allowed here',
}

/** Why a call can't be replayed. Only one whose signature was right and that started nothing is kept, for a time. */
const whyNoReplay = (outcome: string) => WHY_NO_REPLAY[outcome.toLowerCase()] ?? 'Not kept'

function parseOverrideJson(raw: string): { value?: Record<string, unknown>; error?: string } {
  const trimmed = raw.trim()
  if (!trimmed) return { value: undefined }
  try {
    const parsed: unknown = JSON.parse(trimmed)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return { error: 'Override fields must be a JSON object.' }
    }
    return { value: parsed as Record<string, unknown> }
  } catch (err) {
    return { error: err instanceof Error ? `Invalid JSON: ${err.message}` : 'Invalid JSON.' }
  }
}

function DeliveryDetailRow({
  delivery,
  canAct,
  isReplaying,
  onReplay,
}: {
  delivery: WebhookDelivery
  canAct: boolean
  isReplaying: boolean
  onReplay: (deliveryId: string, overrideText: string) => void
}) {
  const [overrideText, setOverrideText] = useState('')
  const [overrideError, setOverrideError] = useState<string | null>(null)
  const overrideId = useId()

  const handleReplayWithOverride = () => {
    const parsed = parseOverrideJson(overrideText)
    if (parsed.error) {
      setOverrideError(parsed.error)
      return
    }
    setOverrideError(null)
    onReplay(delivery.id, overrideText)
  }

  return (
    <tr className="bg-muted/20">
      <td colSpan={5} className="space-y-3 px-4 py-3 text-xs">
        <div className="flex flex-wrap gap-x-6 gap-y-1 text-muted-foreground">
          <span>Profile: <span className="font-mono text-foreground">{delivery.signature_profile}</span></span>
          {delivery.delivery_key && <span>Delivery key: <span className="font-mono text-foreground">{delivery.delivery_key}</span></span>}
          {delivery.replayed_at && <span>Replayed: <span className="text-foreground">{sayTime(delivery.replayed_at)}</span></span>}
        </div>
        {delivery.error && <p role="alert" className="text-destructive">{delivery.error}</p>}
        <div className="space-y-1">
          <p className="font-medium text-foreground">Redacted payload preview</p>
          {delivery.payload_preview ? (
            <pre
              aria-label={`Payload preview for ${delivery.id}`}
              className="max-h-52 overflow-auto rounded-md border border-border bg-background p-2.5 font-mono text-[11px] text-foreground"
            >
              {JSON.stringify(delivery.payload_preview, null, 2)}
            </pre>
          ) : (
            <p className="text-muted-foreground">No payload preview retained.</p>
          )}
        </div>
        {canAct && delivery.can_replay && (
          <div className="space-y-2 border-t border-border pt-2">
            <label htmlFor={overrideId} className="block font-medium text-foreground">
              Optional override JSON for replay
            </label>
            <Textarea
              id={overrideId}
              rows={2}
              value={overrideText}
              onChange={(event) => {
                setOverrideText(event.target.value)
                if (overrideError) setOverrideError(null)
              }}
              placeholder='{"order_total": 120}'
              className="font-mono text-xs"
            />
            {overrideError && <p role="alert" className="text-destructive">{overrideError}</p>}
            <Button size="sm" variant="outline" disabled={isReplaying} onClick={handleReplayWithOverride}>
              <RotateCcw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
              {isReplaying ? 'Replaying…' : 'Replay with overrides'}
            </Button>
          </div>
        )}
      </td>
    </tr>
  )
}

function DeliveryHeader({
  filterId,
  outcome,
  retentionDays,
  isFetching,
  onOutcomeChange,
  onRefresh,
}: {
  filterId: string
  outcome: string
  retentionDays?: number
  isFetching: boolean
  onOutcomeChange: (value: string) => void
  onRefresh: () => void
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="space-y-0.5">
        <h4 className="text-sm font-medium text-foreground">Delivery receipts</h4>
        {typeof retentionDays === 'number' && (
          <p className="text-xs text-muted-foreground">
            Redacted payloads retained for {retentionDays} days.{retentionDays > 0 && ' You can replay a call that arrived safely but started nothing.'}
          </p>
        )}
      </div>
      <div className="flex items-center gap-2">
        <label htmlFor={filterId} className="sr-only">Filter deliveries by outcome</label>
        <select id={filterId} className={SELECT_CLS} value={outcome} onChange={(event) => onOutcomeChange(event.target.value)}>
          {OUTCOME_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>
        <Button type="button" size="sm" variant="outline" disabled={isFetching} aria-label="Refresh deliveries" onClick={onRefresh}>
          <RefreshCw className={`h-3.5 w-3.5 ${isFetching ? 'animate-spin' : ''}`} aria-hidden="true" />
        </Button>
      </div>
    </div>
  )
}

function DeliveryRow({
  delivery,
  expanded,
  canAct,
  isReplaying,
  onToggle,
  onReplay,
}: {
  delivery: WebhookDelivery
  expanded: boolean
  canAct: boolean
  isReplaying: boolean
  onToggle: () => void
  onReplay: (deliveryId: string, overrideText?: string) => void
}) {
  return (
    <Fragment>
      <tr className="hover:bg-muted/20">
        <td className="whitespace-nowrap px-3 py-2 text-foreground">{sayTime(delivery.received_at)}</td>
        <td className="px-3 py-2">
          <StatusBadge status={outcomeVariant(delivery.outcome)} size="sm">{delivery.outcome}</StatusBadge>
        </td>
        <td className="px-3 py-2 font-mono text-foreground">{delivery.http_status}</td>
        <td className="px-3 py-2">
          {delivery.run_id ? (
            <Link href={workflowRunHref(delivery.run_id) as any} className="font-mono text-primary underline-offset-2 hover:underline">
              {delivery.run_id}
            </Link>
          ) : (
            <span className="text-muted-foreground">—</span>
          )}
        </td>
        <td className="whitespace-nowrap px-3 py-2 text-right">
          <div className="inline-flex items-center gap-1.5">
            <Button
              type="button"
              size="sm"
              variant="ghost"
              aria-expanded={expanded}
              aria-label={`${expanded ? 'Hide' : 'Inspect'} delivery ${delivery.id}`}
              onClick={onToggle}
            >
              {expanded ? <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" /> : <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />}
              Payload
            </Button>
            {canAct && !delivery.can_replay && (
              <span className="text-muted-foreground">{whyNoReplay(delivery.outcome)}</span>
            )}
            {canAct && delivery.can_replay && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={isReplaying}
                aria-label={`Replay delivery ${delivery.id}`}
                onClick={() => onReplay(delivery.id)}
              >
                {isReplaying ? 'Replaying…' : 'Replay'}
              </Button>
            )}
          </div>
        </td>
      </tr>
      {expanded && <DeliveryDetailRow delivery={delivery} canAct={canAct} isReplaying={isReplaying} onReplay={onReplay} />}
    </Fragment>
  )
}

function DeliveryTable({
  deliveries,
  expandedId,
  canAct,
  replayingId,
  replayPending,
  onToggle,
  onReplay,
}: {
  deliveries: WebhookDelivery[]
  expandedId: string | null
  canAct: boolean
  replayingId: string | null
  replayPending: boolean
  onToggle: (id: string) => void
  onReplay: (deliveryId: string, overrideText?: string) => void
}) {
  return (
    <div className="overflow-x-auto rounded-md border border-border">
      <table className="w-full text-left text-xs">
        <thead className="border-b border-border bg-muted/40 text-muted-foreground">
          <tr>
            <th className="px-3 py-2 font-medium">Received</th>
            <th className="px-3 py-2 font-medium">Outcome</th>
            <th className="px-3 py-2 font-medium">Status</th>
            <th className="px-3 py-2 font-medium">Run</th>
            <th className="px-3 py-2 text-right font-medium">Actions</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {deliveries.map((delivery) => (
            <DeliveryRow
              key={delivery.id}
              delivery={delivery}
              expanded={expandedId === delivery.id}
              canAct={canAct}
              isReplaying={replayPending && replayingId === delivery.id}
              onToggle={() => onToggle(delivery.id)}
              onReplay={onReplay}
            />
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** PRD-324 US-203: delivery receipt log with redacted payload inspection and 1-click replay. */
export function WebhookDeliveries({ workflowId, retentionDays }: { workflowId: string; retentionDays?: number }) {
  const canAct = useCanAct()
  const filterId = useId()
  const [outcome, setOutcome] = useState('')
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const [replayingId, setReplayingId] = useState<string | null>(null)
  const [replayMessage, setReplayMessage] = useState<string | null>(null)
  const [replayError, setReplayError] = useState<ErrorNoteText | null>(null)

  const query = useWebhookDeliveries(workflowId, { limit: 50, outcome: outcome || undefined })
  const replay = useReplayWebhookDelivery(workflowId)
  const deliveries = query.data && Array.isArray(query.data.deliveries) ? query.data.deliveries : []

  const runReplay = (deliveryId: string, overrideText = '') => {
    const parsed = parseOverrideJson(overrideText)
    if (parsed.error) { setReplayError(parsed.error); return }
    setReplayError(null)
    setReplayMessage(null)
    setReplayingId(deliveryId)
    replay.mutate(
      { deliveryId, override_fields: parsed.value },
      {
        onSuccess: (res) => { setReplayMessage(`Replayed delivery ${res.delivery_id} as run ${res.run_id}.`); setReplayingId(null) },
        onError: (err) => { setReplayError(failureOf(err)); setReplayingId(null) },
      },
    )
  }

  return (
    <div className="space-y-3 rounded-lg border border-border p-3">
      <DeliveryHeader
        filterId={filterId}
        outcome={outcome}
        retentionDays={retentionDays}
        isFetching={query.isFetching}
        onOutcomeChange={setOutcome}
        onRefresh={() => void query.refetch()}
      />
      {replayMessage && <p role="status" className="text-xs text-foreground">{replayMessage}</p>}
      <ErrorNote error={replayError} />
      <LoadFailedNote
        error={query.error == null ? null : errorText(query.error, 'Could not load the calls.')}
        loading={query.isFetching}
        onRetry={() => void query.refetch()}
      />
      {query.isLoading ? (
        <p className="text-xs text-muted-foreground">Loading deliveries…</p>
      ) : query.isError && deliveries.length === 0 ? null : deliveries.length === 0 ? (
        <p className="text-xs text-muted-foreground">No webhook deliveries recorded yet.</p>
      ) : (
        <DeliveryTable
          deliveries={deliveries}
          expandedId={expandedId}
          canAct={canAct}
          replayingId={replayingId}
          replayPending={replay.isLoading}
          onToggle={(id) => setExpandedId(expandedId === id ? null : id)}
          onReplay={runReplay}
        />
      )}
    </div>
  )
}
