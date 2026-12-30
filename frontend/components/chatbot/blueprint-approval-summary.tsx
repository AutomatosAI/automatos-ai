'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — Companion workflow summary & shared helpers for
 * `blueprint_approval@1` cards. Uses semantic dark-mode tokens only.
 */
import { Lock, Sparkles } from 'lucide-react'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import type { BlueprintApprovalCardPayload } from '@/lib/api/pdlc-blueprints'

export function blueprintStatusVariant(status: string): StatusVariant {
  const s = status.toLowerCase()
  if (s === 'active' || s === 'approved' || s === 'live') return 'success'
  if (s === 'failed' || s === 'superseded') return 'error'
  if (s.includes('approval') || s === 'staged') return 'warning'
  return 'info'
}

export function formatBlueprintDigest(digest: string | null | undefined): string {
  if (!digest) return 'Pending build attestation'
  return digest.length > 28 ? `${digest.slice(0, 24)}…` : digest
}

export function extractBlueprintError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

export function BlueprintWorkflowSummary({ card }: { readonly card: BlueprintApprovalCardPayload }) {
  return (
    <div className="rounded-lg border border-border bg-muted/20 p-3 space-y-2 text-xs">
      <div className="flex flex-wrap items-center gap-1.5">
        <StatusBadge status="info">{card.webhook_profile}</StatusBadge>
        <StatusBadge status={card.connection_ready ? 'success' : 'warning'}>
          {card.required_scope_tier} {card.connection_ready ? 'ready' : 'needed'}
        </StatusBadge>
        <StatusBadge status="success">
          <Sparkles className="mr-1 inline h-3 w-3" aria-hidden="true" />
          {card.llm_tokens_at_runtime} LLM tokens
        </StatusBadge>
        <StatusBadge status={card.stg_verified ? 'success' : 'warning'}>
          {card.stg_verified ? 'Staging verified' : 'Staging pending'}
        </StatusBadge>
        {card.scorecard_verified !== undefined && (
          <StatusBadge status={card.scorecard_verified ? 'success' : 'warning'}>
            {card.scorecard_verified ? 'PR & Scorecard verified' : 'Scorecard pending'}
          </StatusBadge>
        )}
      </div>

      <dl className="grid gap-1.5 sm:grid-cols-2 text-muted-foreground">
        <div>
          <dt className="text-[11px] uppercase tracking-wide">Connector action</dt>
          <dd className="font-mono text-foreground">{card.connector_action}</dd>
        </div>
        <div>
          <dt className="text-[11px] uppercase tracking-wide">Attested image digest</dt>
          <dd
            data-testid="blueprint-image-digest"
            className="font-mono text-foreground"
            title={card.image_digest ?? undefined}
          >
            {formatBlueprintDigest(card.image_digest)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] uppercase tracking-wide">Prod target</dt>
          <dd className="font-mono text-foreground">
            {card.prod_namespace} · {card.prod_replicas} {card.prod_replicas === 1 ? 'replica' : 'replicas'}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] uppercase tracking-wide">PII redacted fields</dt>
          <dd className="mt-0.5 flex flex-wrap gap-1">
            {card.redact_fields.length > 0 ? (
              card.redact_fields.map((field) => (
                <StatusBadge key={field} status="neutral">
                  <Lock className="mr-1 inline h-3 w-3" aria-hidden="true" />
                  {field}
                </StatusBadge>
              ))
            ) : (
              <span className="text-muted-foreground">None declared</span>
            )}
          </dd>
        </div>
      </dl>
    </div>
  )
}
