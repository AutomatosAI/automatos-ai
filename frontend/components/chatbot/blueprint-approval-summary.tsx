'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — Companion workflow summary & shared helpers for
 * `blueprint_approval@1` cards. Uses semantic dark-mode tokens only.
 */
import type { ReactNode } from 'react'
import { AlertTriangle, CheckCircle2, EyeOff } from 'lucide-react'

import type { StatusVariant } from '@/components/shared'
import type { BlueprintApprovalCardPayload } from '@/lib/api/pdlc-blueprints'
import { sayChecks, sayConnection, sayHidden, sayStaging } from './blueprint-approval-words'

export function blueprintStatusVariant(status: string): StatusVariant {
  const s = status.toLowerCase()
  if (s === 'active' || s === 'approved' || s === 'live') return 'success'
  if (s === 'failed' || s === 'superseded') return 'error'
  if (s.includes('approval') || s === 'staged') return 'warning'
  return 'info'
}

function Fact({ ok, children }: { readonly ok: boolean; readonly children: ReactNode }) {
  const Icon = ok ? CheckCircle2 : AlertTriangle
  return (
    <li className="flex items-start gap-2 text-foreground">
      <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${ok ? 'text-success' : 'text-warning'}`} aria-hidden="true" />
      <span className="min-w-0">{children}</span>
    </li>
  )
}

function Code({ name, children }: { readonly name: string; readonly children: ReactNode }) {
  return (
    <div>
      <dt>{name}</dt>
      <dd className="break-all font-mono text-foreground">{children}</dd>
    </div>
  )
}

/** The same facts as codes, for engineers. Closed until somebody opens it. */
function TechnicalDetails({ card }: { readonly card: BlueprintApprovalCardPayload }) {
  return (
    <details data-testid="blueprint-technical-details">
      <summary className="cursor-pointer text-muted-foreground">Technical details</summary>
      <dl className="mt-2 grid gap-1.5 text-muted-foreground sm:grid-cols-2">
        <Code name="Connector action">{card.connector_action}</Code>
        <Code name="Permission">{card.required_scope_tier} {card.connection_ready ? 'ready' : 'needed'}</Code>
        <Code name="Webhook profile">{card.webhook_profile}</Code>
        <Code name="Cost of each run">{card.llm_tokens_at_runtime} LLM tokens</Code>
        <Code name="Prod target">
          {card.prod_namespace} · {card.prod_replicas} {card.prod_replicas === 1 ? 'replica' : 'replicas'}
        </Code>
        <Code name="Redacted fields">{card.redact_fields.join(', ') || 'none'}</Code>
      </dl>
    </details>
  )
}

/** What helps somebody decide, in words, with what is not ready said as plainly as what is. */
export function BlueprintWorkflowSummary({ card }: { readonly card: BlueprintApprovalCardPayload }) {
  return (
    <div className="rounded-lg border border-border bg-muted/20 p-3 space-y-2 text-xs">
      <ul className="space-y-1" data-testid="blueprint-facts">
        <Fact ok={card.stg_verified}>{sayStaging(card)}</Fact>
        {card.scorecard_verified !== undefined && <Fact ok={card.scorecard_verified}>{sayChecks(card.scorecard_verified)}</Fact>}
        <Fact ok={card.connection_ready}>{sayConnection(card)}</Fact>
        <li className="flex items-start gap-2 text-foreground">
          <EyeOff className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span className="min-w-0 break-words">{sayHidden(card.redact_fields)}</span>
        </li>
      </ul>
      <TechnicalDetails card={card} />
    </div>
  )
}
