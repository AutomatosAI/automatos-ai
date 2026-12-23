'use client'

/**
 * One approval with its answer buttons, in Governance and inside its ticket (PRD-252 R1, ticket-approvals.tsx).
 *
 * PRD-315 7.1: it leads with what it is about (the ticket, or the tool in words), then who asks and what each answer
 * does. The oversight note is drawn only for a risk somebody set. The approval's number, the store's subject key and
 * the tool's own name are under Details, closed at first. 7.3: the buttons say Approve and Reject; the calls behind
 * them are the ones they were (`/grant`, `/deny`). PRD-292 §4.10: a viewer reads it, and no button that decides is drawn.
 */
import { useId } from 'react'
import { Ban, Check, X } from 'lucide-react'
import { toast } from 'sonner'

import { ReadAndSign } from '@/components/changes/read-and-sign'
import { Button } from '@/components/ui/button'
import { OversightNote } from '@/components/widgets/oversight-note'
import { useDenyApproval, useGrantApproval, useRevokeApproval } from '@/hooks/use-approval-grants'
import { isChangeGrant } from '@/lib/changes/grant'
import type { ListedGrant } from '@/lib/governance/approval-groups'
import { APPROVE, REJECT, knownRisk, statusWord } from '@/lib/governance/approval-words'
import { executedOutcomeLine, executedResultOf, refusedClickLine } from '@/lib/grant-outcome'
import { CARD_ACTION_BUTTON, CARD_ACTION_ICON, CardActions } from '../card-actions'
import { useCanAct } from '../use-can-act'
import { ApprovalDetails } from './approval-details'
import {
  answersDo, approvalFacts, approvalLead, approvalTicket, askedByLine, costLine, decisionFailedLine, decisionLine,
  whenLabel, whyItWaits,
} from './grant-words'
import { StatusChip } from './status-chip'

const PENDING = 'pending'
const GRANTED = 'granted'

/** Its lead, who asks and for which ticket, and when; beside them, the decision so far. */
function GrantHeader({ grant, leadId }: { readonly grant: ListedGrant; readonly leadId: string }) {
  const whose = [askedByLine(grant), approvalTicket(grant)].filter(Boolean).join(' · ')
  const cost = costLine(grant.estimated_cost_usd)
  return (
    <div className="flex items-start justify-between gap-2">
      <div className="min-w-0">
        <p id={leadId} className="line-clamp-2 break-words text-sm font-medium" data-testid="approval-lead">{approvalLead(grant)}</p>
        {whose && <p className="mt-0.5 line-clamp-2 break-words text-xs text-muted-foreground">{whose}</p>}
        <p className="mt-0.5 text-xs text-muted-foreground">
          Requested {whenLabel(grant.requested_at)}
          {grant.expires_at && <> · {grant.stopped_waiting === 'expired' ? 'expired' : 'expires'} {whenLabel(grant.expires_at)}</>}
          {cost && <> · {cost}</>}
        </p>
      </div>
      <StatusChip status={grant.status}>{statusWord(grant.status, grant.kind)}</StatusChip>
    </div>
  )
}

/** Why it waits: the card's own question (PRD-256 FX-008, as the chat card shows it), else the server's reason. */
function GrantReason({ grant }: { readonly grant: ListedGrant }) {
  if (grant.question_md) return <p className="whitespace-pre-line break-words text-xs">{grant.question_md}</p>
  const why = whyItWaits(grant)
  return why ? <p className="break-words text-xs text-muted-foreground">{why}</p> : null
}

type Decide = { readonly mutateAsync: (id: number) => Promise<unknown>; readonly isLoading: boolean }

/** The answer buttons the approval still takes: Approve and Reject while it waits, Revoke once approved. */
function GrantActions({ grant, leadId }: { readonly grant: ListedGrant; readonly leadId: string }) {
  const approve = useGrantApproval()
  const reject = useDenyApproval()
  const revoke = useRevokeApproval()
  const canAct = useCanAct()
  const busy = approve.isLoading || reject.isLoading || revoke.isLoading

  const act = async (mut: Decide, decision: 'granted' | 'denied' | 'revoked') => {
    try {
      const res = await mut.mutateAsync(grant.id)
      // P256-FIX-N17-2 (F444): a yes whose call failed says so, never "approved".
      const executed = decision === 'granted' ? executedResultOf(res) : undefined
      if (executed?.success === false) toast.error(executedOutcomeLine(executed))
      else toast.success(decisionLine(grant, decision))
    } catch (err) {
      // P256-FIX-N17-3 (F439): an expired or replaced card says so, in the server's words.
      toast.error(refusedClickLine(err, decisionFailedLine(grant, decision)))
    }
  }

  if (!canAct) return null
  const shared = { size: 'sm', disabled: busy, className: CARD_ACTION_BUTTON, 'aria-describedby': leadId } as const
  if (grant.status === PENDING) {
    return (
      <CardActions>
        <Button {...shared} variant="outline" onClick={() => act(reject, 'denied')}>
          <X className={CARD_ACTION_ICON} /> {REJECT}
        </Button>
        {/* PRD-316: a change is approved by a signature over what it does, never by this click. */}
        {isChangeGrant(grant) ? <ReadAndSign changeId={grant.subject_id} reason={grant.reason} describedBy={leadId} /> : (
          <Button {...shared} onClick={() => act(approve, 'granted')}>
            <Check className={CARD_ACTION_ICON} /> {APPROVE}
          </Button>
        )}
      </CardActions>
    )
  }
  if (grant.status !== GRANTED) return null
  return (
    <CardActions>
      <Button {...shared} variant="outline" onClick={() => act(revoke, 'revoked')}>
        <Ban className={CARD_ACTION_ICON} /> Revoke
      </Button>
    </CardActions>
  )
}

export function GrantCard({ grant }: { grant: ListedGrant }) {
  const leadId = useId()
  const { oversight } = grant
  const risk = knownRisk(oversight?.risk_class)
  return (
    <div className="flex flex-col gap-2 rounded border border-border bg-background/50 p-3" data-testid="approval-card">
      <GrantHeader grant={grant} leadId={leadId} />
      <GrantReason grant={grant} />
      {/* The Art.14 note: the approval cards' shared presentation. */}
      {oversight && risk && <OversightNote tier={oversight.tier} riskClass={risk} rationale={oversight.rationale} />}
      {grant.status === PENDING && <p className="text-xs text-muted-foreground" data-testid="approval-effect">{answersDo(grant)}</p>}
      <ApprovalDetails facts={approvalFacts(grant)} />
      <GrantActions grant={grant} leadId={leadId} />
    </div>
  )
}
