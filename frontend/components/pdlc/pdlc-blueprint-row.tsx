'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — Single Automation Blueprint row inside PDLC Studio.
 * Renders status badges, staging confirmation drawer, and inline unified approval card.
 */
import { BlueprintApprovalCard } from '@/components/chatbot/blueprint-approval-card'
import { blueprintStatusVariant } from '@/components/chatbot/blueprint-approval-summary'
import { isSettled } from '@/components/chatbot/blueprint-approval-words'
import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import type {
  ApproveProdBlueprintResponse,
  BlueprintApprovalCardPayload,
  PdlcBlueprintRecord,
  StageBlueprintResponse,
} from '@/lib/api/pdlc-blueprints'
import { PdlcBlueprintStageForm } from './pdlc-blueprint-stage-form'

/** It opens the card. The button that approves is in the card, and has another name. */
function approvalButton(status: string, isOpen: boolean): string {
  if (isSettled(status)) return isOpen ? 'Hide details' : 'Show details'
  return isOpen ? 'Hide approval' : 'Review approval'
}

export interface PdlcBlueprintRowProps {
  readonly blueprint: PdlcBlueprintRecord
  readonly canManage: boolean
  readonly isStaging: boolean
  readonly isApprovalOpen: boolean
  readonly approvalCard: BlueprintApprovalCardPayload | null
  readonly onToggleStage: () => void
  readonly onToggleApproval: () => void
  readonly onStaged: (res: StageBlueprintResponse) => void
  readonly onApproved: (res: ApproveProdBlueprintResponse) => void
}

export function PdlcBlueprintRow({
  blueprint,
  canManage,
  isStaging,
  isApprovalOpen,
  approvalCard,
  onToggleStage,
  onToggleApproval,
  onStaged,
  onApproved,
}: PdlcBlueprintRowProps) {
  return (
    <div
      data-testid={`blueprint-row-${blueprint.id}`}
      className="rounded-lg border border-border bg-muted/20 p-3 space-y-2.5 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-semibold text-foreground">{blueprint.trigger_event}</span>
            <StatusBadge status={blueprintStatusVariant(blueprint.status)}>
              {blueprint.status.replace(/_/g, ' ')}
            </StatusBadge>
            <StatusBadge status="info">{blueprint.webhook_profile}</StatusBadge>
          </div>
          {blueprint.connector_action && (
            <p className="font-mono text-muted-foreground">{blueprint.connector_action}</p>
          )}
        </div>
        {canManage && (
          <div className="flex flex-wrap gap-1.5">
            {blueprint.status === 'draft' ? (
              <Button type="button" size="sm" variant="outline" onClick={onToggleStage}>
                Review Staging
              </Button>
            ) : (
              <Button type="button" size="sm" variant="outline" onClick={onToggleApproval}>
                {approvalButton(blueprint.status, isApprovalOpen)}
              </Button>
            )}
          </div>
        )}
      </div>

      {isStaging && (
        <PdlcBlueprintStageForm
          blueprint={blueprint}
          onCancel={onToggleStage}
          onStaged={onStaged}
        />
      )}

      {isApprovalOpen && <BlueprintApprovalCard blueprintId={blueprint.id} card={approvalCard} onApproved={onApproved} />}
    </div>
  )
}
