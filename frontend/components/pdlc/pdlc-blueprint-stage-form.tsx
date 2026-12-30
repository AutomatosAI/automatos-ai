'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — Staging preview confirmation form for Automation Blueprints.
 * Enforces explicit human confirmation of the rendered staging connector action, webhook profile,
 * allowlist emails, and PII redact fields before calling `POST /api/v1/pdlc/blueprints/{id}/stage`.
 */
import { useState } from 'react'

import { extractBlueprintError } from '@/components/chatbot/blueprint-approval-summary'
import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  stagePdlcBlueprint,
  type PdlcBlueprintRecord,
  type StageBlueprintResponse,
} from '@/lib/api/pdlc-blueprints'

function parseAllowlist(raw: string): string[] {
  return [...new Set(raw.split(',').map((s) => s.trim()).filter(Boolean))]
}

export interface PdlcBlueprintStageFormProps {
  readonly blueprint: PdlcBlueprintRecord
  readonly onStaged: (res: StageBlueprintResponse) => void
  readonly onCancel: () => void
}

export function PdlcBlueprintStageForm({
  blueprint,
  onStaged,
  onCancel,
}: PdlcBlueprintStageFormProps) {
  const [allowlistText, setAllowlistText] = useState((blueprint.allowlist ?? []).join(', '))
  const [confirmed, setConfirmed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const connectorAction = blueprint.connector_action ?? ''
  const redactFields = blueprint.redact_fields ?? []
  const parsedAllowlist = parseAllowlist(allowlistText)
  const allowlistRequired = (blueprint.allowlist_count ?? 0) > 0
  const allowlistReady = !allowlistRequired || parsedAllowlist.length > 0

  const handleStage = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!confirmed || !allowlistReady) {
      setError('Confirm the rendered staging preview and allowlist emails before activating staging.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const res = await stagePdlcBlueprint(blueprint.id, {
        confirmed: true,
        confirmed_connector_action: connectorAction,
        confirmed_allowlist: parsedAllowlist,
        confirmed_redact_fields: redactFields,
        confirmed_webhook_profile: blueprint.webhook_profile,
      })
      onStaged(res)
    } catch (err) {
      setError(extractBlueprintError(err, 'Could not stage automation blueprint.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleStage(e)}
      data-testid={`blueprint-stage-form-${blueprint.id}`}
      className="rounded-lg border border-border bg-card p-3 space-y-2.5 text-xs"
    >
      <p className="font-semibold text-foreground">Staging (`stg`) rendered preview</p>
      <dl className="grid gap-1.5 sm:grid-cols-2 text-muted-foreground">
        <div>
          <dt className="text-[11px] uppercase tracking-wide">Connector action</dt>
          <dd className="font-mono text-foreground">{connectorAction || '—'}</dd>
        </div>
        <div>
          <dt className="text-[11px] uppercase tracking-wide">Webhook profile</dt>
          <dd className="font-mono text-foreground">{blueprint.webhook_profile}</dd>
        </div>
        <div>
          <dt className="text-[11px] uppercase tracking-wide">PII redact fields</dt>
          <dd className="mt-0.5 flex flex-wrap gap-1">
            {redactFields.length > 0 ? (
              redactFields.map((field) => (
                <StatusBadge key={field} status="neutral">{field}</StatusBadge>
              ))
            ) : (
              <span className="text-muted-foreground">None declared</span>
            )}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] uppercase tracking-wide">Recorded allowlist</dt>
          <dd className="font-mono text-foreground">
            {blueprint.allowlist_count !== undefined
              ? `${blueprint.allowlist_count} recipient(s)${blueprint.allowlist_sha256 ? ` · ${blueprint.allowlist_sha256.slice(0, 10)}…` : ''}`
              : parsedAllowlist.length > 0
                ? `${parsedAllowlist.length} recipient(s)`
                : 'None configured'}
          </dd>
        </div>
      </dl>

      <div className="space-y-1">
        <label htmlFor={`blueprint-allowlist-${blueprint.id}`} className="block font-medium text-foreground">
          Confirm staging allowlist emails{allowlistRequired ? ' (required)' : ' (optional, comma-separated)'}
        </label>
        <Input
          id={`blueprint-allowlist-${blueprint.id}`}
          aria-label="Confirm staging allowlist emails"
          className="h-8 font-mono text-xs"
          placeholder="ops-stg@acme.example, qa@acme.example"
          value={allowlistText}
          onChange={(e) => setAllowlistText(e.target.value)}
          disabled={busy}
        />
      </div>

      <label className="flex items-start gap-2 cursor-pointer text-foreground">
        <input
          type="checkbox"
          data-testid={`blueprint-stage-confirm-${blueprint.id}`}
          checked={confirmed}
          onChange={(e) => setConfirmed(e.target.checked)}
          className="mt-0.5 h-3.5 w-3.5 rounded border-border accent-primary"
          disabled={busy}
        />
        <span>
          I confirm this staging connector action, webhook profile, allowlist, and PII redaction preview.
        </span>
      </label>

      {error && <p role="alert" className="text-destructive">{error}</p>}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" size="sm" disabled={!confirmed || !allowlistReady || busy}>
          {busy ? 'Staging…' : 'Stage for Staging'}
        </Button>
        <Button type="button" size="sm" variant="outline" disabled={busy} onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </form>
  )
}
