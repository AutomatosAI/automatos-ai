'use client'

/**
 * PRD-287 §4.5, section 5 (US-401, D2, D21) — "Limit this workspace to chosen models": the switch, one
 * sentence on what it does, and while it is on, the list. An owner or admin switches it and changes the
 * list; anyone else reads its state and the list, with no switch and no buttons. Switching on and
 * taking a model off are previewed first (`use-limit-change.ts`, `limit-change-dialog.tsx`).
 *
 * Who may change it is the tab's role check (the same source as the key controls) and the route's own
 * `can_change`: both must say yes, so no control is offered that the route would refuse.
 */
import { useEffect, useId, useRef } from 'react'

import { ErrorState } from '@/components/shared/error-state'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { MODELS_LIMIT_ANCHOR } from '@/lib/settings/models-links'
import { providerLabels } from '../models-header'
import { MANAGERS_ONLY } from '../models-copy'
import { useModelsSummary } from '../use-models-summary'
import { LIMIT_DESCRIPTION, LIMIT_OFF, LIMIT_ON, LIMIT_READ_FAILED, LIMIT_STATE_LABEL, LIMIT_TITLE, LOADING_LIMIT } from './limit-copy'
import { LimitChangeDialog } from './limit-change-dialog'
import { LimitList } from './limit-list'
import type { PendingChange } from './limit-types'
import { useLimitChange } from './use-limit-change'
import { useModelLimit } from './use-model-limit'

export interface LimitSectionProps {
  /** An owner or admin of the workspace (the routes need `workspace:manage`). */
  canManage: boolean
}

interface SwitchRowProps {
  limited: boolean
  canChange: boolean
  busy: boolean
  onSwitch: (on: boolean) => void
}

function SwitchRow({ limited, canChange, busy, onSwitch }: SwitchRowProps) {
  const switchId = useId()
  const state = limited ? LIMIT_ON : LIMIT_OFF
  if (!canChange) {
    return (
      <p className="text-sm" data-testid="limit-state">
        {LIMIT_STATE_LABEL}: <span className="font-medium">{state}</span>
      </p>
    )
  }
  return (
    <div className="flex items-center gap-3">
      <Switch id={switchId} checked={limited} disabled={busy} onCheckedChange={onSwitch} />
      <Label htmlFor={switchId} className="text-sm font-normal">{LIMIT_TITLE}</Label>
      <span className="text-xs text-muted-foreground" data-testid="limit-state">{state}</span>
    </div>
  )
}

/** A dialog per pending change: a new change starts with the move unticked. */
function pendingKey(pending: PendingChange | null): string {
  if (!pending) return 'none'
  return pending.kind === 'remove' ? `remove:${pending.model.provider}:${pending.model.model_id}` : pending.kind
}

/** Scroll to the section once it is drawn, when the address names it (the popup's footer links here). */
function useAnchorScroll(ready: boolean) {
  const ref = useRef<HTMLDivElement>(null)
  const scrolled = useRef(false)
  useEffect(() => {
    if (!ready || scrolled.current || typeof window === 'undefined') return
    if (window.location.hash !== `#${MODELS_LIMIT_ANCHOR}`) return
    scrolled.current = true
    ref.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  }, [ready])
  return ref
}

function LimitBody({ canManage }: LimitSectionProps) {
  const limit = useModelLimit()
  const summary = useModelsSummary()
  const flow = useLimitChange(limit.read, limit.refresh)
  if (limit.loading) return <p className="text-sm text-muted-foreground">{LOADING_LIMIT}</p>
  if (limit.failed || !limit.read) return <ErrorState description={LIMIT_READ_FAILED} onRetry={limit.retry} className="py-4" />
  const { read } = limit
  const canChange = canManage && read.can_change
  return (
    <div className="space-y-4">
      <SwitchRow limited={read.limited} canChange={canChange} busy={flow.busy} onSwitch={flow.askSwitch} />
      {!canChange && <p className="text-xs text-muted-foreground" data-testid="limit-managers-only">{MANAGERS_ONLY}</p>}
      {flow.error && !flow.pending && <p role="alert" className="text-sm text-destructive" data-testid="limit-refusal">{flow.error}</p>}
      {read.limited && (
        <LimitList models={read.models} groups={summary.answer?.provider_groups ?? null} canChange={canChange}
          busy={flow.busy} onRemove={flow.askRemove} onAdded={limit.refresh} />
      )}
      <LimitChangeDialog key={pendingKey(flow.pending)} pending={flow.pending} labels={providerLabels(summary.answer)}
        busy={flow.busy} error={flow.error} onConfirm={flow.confirm} onCancel={flow.cancel} />
    </div>
  )
}

export function LimitSection({ canManage }: LimitSectionProps) {
  const limit = useModelLimit()
  const ref = useAnchorScroll(limit.read !== null)
  return (
    <div ref={ref} id={MODELS_LIMIT_ANCHOR}>
      <Card className="glass-card border-border/40" data-testid="model-limit">
        <CardHeader className="pb-3">
          <CardTitle className="text-base">{LIMIT_TITLE}</CardTitle>
          <CardDescription className="text-xs">{LIMIT_DESCRIPTION}</CardDescription>
        </CardHeader>
        <CardContent className="pt-0">
          <LimitBody canManage={canManage} />
        </CardContent>
      </Card>
    </div>
  )
}
