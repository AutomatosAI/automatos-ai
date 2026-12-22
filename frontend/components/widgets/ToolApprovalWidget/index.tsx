'use client'

/**
 * ToolApprovalWidget (PRD-193 S3, P2-12)
 *
 * In-chat card for a confirmation-gated tool call awaiting approval: the
 * action in words, a human-readable params digest, AI-Act oversight tier +
 * rationale, and Approve / Reject wired to the PRD-181 approval-grant API (its
 * first frontend consumer). Cloned from MissionApprovalWidget — shared
 * presentation, different behaviour (a grant is granted/denied; a mission is
 * PATCHed) — deliberately NOT generalised (revisit on a third card).
 *
 * PRD-315 7.1, 7.3: the tool's own name, its permission level and the approval's
 * number are under Details; a risk nobody set is left out; the buttons say
 * Approve and Reject. `onDecided` still tells 'approved' or 'denied'.
 *
 * Approving resumes the interrupted execution server-side (PRD-193 S4); the
 * card reflects the executed result honestly — a failed resume is shown as a
 * failure, never a fake success.
 *
 * PRD-260 T-005c: Play's chat renders this same card inline in Auto's reply and
 * passes onDecided, told once an approve or a reject went through, so Auto stops
 * waiting on the owner. Studio's canvas passes none.
 *
 * PRD-261 A-12c: the card is a protected surface. The exported widget wraps it
 * in ProtectedSurface (components/theme-host/protected-surface.tsx). What is
 * guaranteed: the card's own two boxes (the host and its inner wrapper) keep
 * every guarded property (display, visibility, opacity, clicks, position, the
 * transforms, masks, zoom, size) against every stylesheet rule, and the
 * server's scope check refuses any theme selector that names either wrapper,
 * so no theme rule reaches the card, or anything inside it, by name. What is a
 * review rule (docs/theme-host/css-layer-model.md): a generic selector such as
 * `button` that matches the card's elements without naming the card, a rule on
 * an ancestor, an element drawn over the card, and a theme's code in the page.
 *
 * PRD-268 US-C20c: a card that carries `approval_view` also shows who asked, the action, its
 * target, the exact preview and the rule that asked, before the buttons, and answers keys 1 (Reject)
 * and 3 (Approve) while it has focus (approval-view-parts.tsx). Without one it is today's.
 */

import { useState } from 'react'
import { Check, ShieldCheck, X } from 'lucide-react'
import { WidgetBase } from '../WidgetBase'
import { registerWidget } from '../registry'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { MarkdownView } from '@/components/shared/markdown-view'
import { OversightNote } from '../oversight-note'
import { ApprovalViewParts, useApprovalCardBody } from '../approval-view-parts'
import { ApprovalDetails } from '@/components/command-center/governance/approval-details'
import { TOOL_APPROVAL_TITLE, UNNAMED_ACTION } from '@/lib/chat/approvals'
import { APPROVE, REJECT, approvalToolWords, cardShowsRisk, knownRisk } from '@/lib/governance/approval-words'
import { ProtectedSurface } from '@/components/theme-host/protected-surface'
import { useDenyApproval, useGrantApproval } from '@/hooks/use-approval-grants'
import type { ToolApprovalWidgetData, WidgetBaseProps, WidgetDefinition, WidgetMetadata } from '../types'
import { toast } from 'sonner'
import { executedOutcomeLine, executedResultOf, refusedClickLine } from '@/lib/grant-outcome'
import { cn } from '@/lib/utils'

// P256-FIX-N17-2: the outcome line lives in lib/grant-outcome, shared with the Governance inbox.
export { executedOutcomeLine }

/** What the owner decided on the card. */
export type ApprovalDecision = 'approved' | 'denied'

export interface ToolApprovalWidgetProps extends WidgetBaseProps<ToolApprovalWidgetData> {
  /** Told once an approve or a reject went through (never after a failed call). */
  onDecided?: (decision: ApprovalDecision) => void
}

/** Under Details: what only somebody looking into the call needs. */
function callFacts({ grant_id, action, permission_level }: ToolApprovalWidgetData) {
  return [
    { label: 'Approval number', value: String(grant_id) },
    ...(action ? [{ label: 'Tool', value: action }] : []),
    ...(permission_level ? [{ label: 'Permission', value: permission_level }] : []),
  ]
}

/**
 * The badge beside the title, unless it is this action's own name: the card says that first, in words, and the badge
 * would say it as done ("Deleted a document") while it still waits.
 */
function badgeOf(metadata: WidgetMetadata, action: string): WidgetMetadata | undefined {
  return metadata?.source?.name === (action || UNNAMED_ACTION) ? undefined : metadata
}

/** Every place the card renders gets it guarded (the canvas, a chat reply, a theme's page). */
export function ToolApprovalWidget(props: ToolApprovalWidgetProps) {
  return (
    <ProtectedSurface surface="tool-approval">
      <ToolApprovalCard {...props} />
    </ProtectedSurface>
  )
}

function ToolApprovalCard({
  title,
  data,
  metadata,
  isActive,
  isLoading,
  error,
  onClose,
  onMaximize,
  onRefresh,
  onDecided,
}: ToolApprovalWidgetProps) {
  const grantApproval = useGrantApproval()
  const denyApproval = useDenyApproval()
  const [done, setDone] = useState<'approved' | 'denied' | null>(null)
  const [outcome, setOutcome] = useState<string>('')

  const busy = grantApproval.isLoading || denyApproval.isLoading
  const paramEntries = Object.entries(data.params || {})

  const handleApprove = async () => {
    try {
      const executed = executedResultOf(await grantApproval.mutateAsync(data.grant_id))
      const line = executedOutcomeLine(executed)
      setOutcome(line)
      setDone('approved')
      onDecided?.('approved')
      if (executed && executed.success === false) {
        toast.error(line)
      } else {
        toast.success(line)
      }
    } catch (err) {
      toast.error(refusedClickLine(err, 'Failed to approve the action'))
    }
  }

  const handleReject = async () => {
    try {
      await denyApproval.mutateAsync(data.grant_id)
      setOutcome('Rejected. The action will not run.')
      setDone('denied')
      onDecided?.('denied')
      toast.info('Action rejected')
    } catch (err) {
      toast.error(refusedClickLine(err, 'Failed to reject the action'))
    }
  }

  const heading = title || TOOL_APPROVAL_TITLE
  const card = useApprovalCardBody(data.approval_view, String(data.grant_id), heading, {
    refuse: handleReject,
    allowOnce: handleApprove,
    disabled: busy || done !== null,
  })

  return (
    <WidgetBase
      title={heading}
      icon={<ShieldCheck className="h-4 w-4" />}
      metadata={badgeOf(metadata, data.action)}
      isActive={isActive}
      isLoading={isLoading}
      error={error}
      onClose={onClose}
      onMaximize={onMaximize}
      onRefresh={onRefresh}
    >
      <div {...card.body}>
        <div>
          <p className="text-sm font-medium break-words" data-testid="approval-lead">{approvalToolWords(data.action, data.params)}</p>
          {data.question_md ? (
            <MarkdownView density="compact" className="mt-0.5 text-xs">
              {data.question_md}
            </MarkdownView>
          ) : data.message && (
            <p className="text-xs text-muted-foreground mt-0.5">{data.message}</p>
          )}
        </div>

        {/* AI-Act oversight banner — clone of the mission card's presentation. */}
        {cardShowsRisk(data) && (
          <OversightNote tier={data.risk_tier} riskClass={knownRisk(data.risk_class)} rationale={data.oversight_rationale} />
        )}

        {/* The exact call being approved — key/value digest, never raw JSON. */}
        {paramEntries.length > 0 && (
          <dl className="space-y-0.5 max-h-40 overflow-y-auto rounded border border-border bg-muted/40 px-2 py-1.5">
            {paramEntries.map(([key, value]) => (
              <div key={key} className="flex items-baseline gap-2 text-xs">
                <dt className="shrink-0 font-mono text-muted-foreground">{key}</dt>
                <dd className="min-w-0 truncate font-mono" title={String(value)}>
                  {String(value)}
                </dd>
              </div>
            ))}
          </dl>
        )}

        {card.view && <ApprovalViewParts view={card.view} ruleId={card.ruleId} />}

        <ApprovalDetails facts={callFacts(data)} />

        {done ? (
          <p className="text-sm text-muted-foreground" role="status">
            {outcome}
          </p>
        ) : (
          <div className="space-y-2">
            <p className="text-xs text-muted-foreground">Approve and it runs. Reject and it does not.</p>
            <div className="flex gap-2">
              <Button size="sm" disabled={busy} onClick={handleApprove} className={cn('flex-1', TOUCH_TARGET)} {...card.allowOnceKey}>
                <Check className="h-4 w-4 mr-1" />{' '}
                {grantApproval.isLoading ? 'Approving…' : APPROVE}
              </Button>
              <Button size="sm" variant="outline" disabled={busy} onClick={handleReject} className={TOUCH_TARGET} {...card.refuseKey}>
                <X className="h-4 w-4 mr-1" /> {REJECT}
              </Button>
            </div>
          </div>
        )}
      </div>
    </WidgetBase>
  )
}

export const ToolApprovalWidgetDef: WidgetDefinition<ToolApprovalWidgetData> = {
  type: 'tool_approval',
  displayName: 'Action Approval',
  description: 'Approve or reject a confirmation-gated tool call',
  icon: ShieldCheck,
  component: ToolApprovalWidget,
  defaultSize: { width: 5, height: 4 },
  minSize: { width: 4, height: 3 },
  capabilities: ['refreshable'],
}

// Register the widget (importing this module auto-registers it)
registerWidget(ToolApprovalWidgetDef)
