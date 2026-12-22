'use client'

/**
 * PRD-293 US-405 (PRD-287 US-401) — "Limit this workspace to chosen models": the switch, and while it is on the
 * list of chosen models. Switching it, and taking a model off, ask first in a dialog that says which agents would
 * stop and offers to move them. An owner or admin changes it; anyone else reads whether it is on, with who can
 * change it.
 *
 * The card carries the anchor `#model-limit` the model popup links to; the shell scrolls to it.
 */
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { LimitChangeDialog } from '@/components/settings/models/limit/limit-change-dialog'
import {
  LIMIT_DESCRIPTION, LIMIT_OFF, LIMIT_ON, LIMIT_READ_FAILED, LIMIT_TITLE, LOADING_LIMIT,
} from '@/components/settings/models/limit/limit-copy'
import { LimitList } from '@/components/settings/models/limit/limit-list'
import type { PendingChange } from '@/components/settings/models/limit/limit-types'
import { useLimitChange } from '@/components/settings/models/limit/use-limit-change'
import { useModelLimit } from '@/components/settings/models/limit/use-model-limit'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { Switch } from '@/components/ui/switch'
import { MODELS_LIMIT_ANCHOR } from '@/lib/settings/models-links'
import { MANAGERS_ONLY } from './copy'
import { providerLabelsOf } from './provider-facts'

const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

export interface LimitCardProps {
  readonly readOnly: boolean
  readonly summary: ModelsSummaryAnswer | null
}

/** A dialog per pending change: a new change starts with the move unticked. */
function pendingKey(pending: PendingChange | null): string {
  if (!pending) return 'none'
  return pending.kind === 'remove' ? `remove:${pending.model.provider}:${pending.model.model_id}` : pending.kind
}

function LimitBody({ readOnly, summary }: LimitCardProps) {
  const limit = useModelLimit()
  const flow = useLimitChange(limit.read, limit.refresh)
  if (limit.loading) return <p role="status" className={NOTE_CLASS}>{LOADING_LIMIT}</p>
  if (limit.failed || !limit.read) {
    return <div className="py-4"><LoadFailed message={LIMIT_READ_FAILED} onRetry={limit.retry} testId="limit-failed" /></div>
  }
  const { read } = limit
  const canChange = !readOnly && read.can_change
  const groups = summary?.provider_groups ?? null
  return (
    <>
      <SettingRow
        label={LIMIT_TITLE} readOnly={!canChange} value={read.limited ? LIMIT_ON : LIMIT_OFF} testId="limit-switch"
        lockedReason={canChange ? undefined : MANAGERS_ONLY}
        control={(ids) => (
          <Switch id={ids.controlId} aria-describedby={ids.helpId} checked={read.limited} disabled={flow.busy}
            onCheckedChange={flow.askSwitch} />
        )}
      >
        {flow.error && !flow.pending && <p role="alert" className="m-0 text-xs text-destructive" data-testid="limit-refusal">{flow.error}</p>}
      </SettingRow>
      {read.limited && (
        <LimitList models={read.models} groups={groups} canChange={canChange} busy={flow.busy}
          onRemove={flow.askRemove} onAdded={limit.refresh} />
      )}
      <LimitChangeDialog key={pendingKey(flow.pending)} pending={flow.pending} labels={providerLabelsOf(summary)}
        busy={flow.busy} error={flow.error} onConfirm={flow.confirm} onCancel={flow.cancel} />
    </>
  )
}

export function LimitCard(props: LimitCardProps) {
  return (
    <div id={MODELS_LIMIT_ANCHOR}>
      <SettingsCard alwaysOpen title={LIMIT_TITLE} description={LIMIT_DESCRIPTION} testId="model-limit">
        <LimitBody {...props} />
      </SettingsCard>
    </div>
  )
}
