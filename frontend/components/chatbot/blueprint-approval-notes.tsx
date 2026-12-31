/** The two notes of an automation's approval card: what has to be connected first, and what saying yes did. */
import Link from 'next/link'
import { AlertTriangle, CheckCircle2 } from 'lucide-react'

import type { NamedCode } from '@/components/pdlc/build-to-approve'
import { PromotionStarted } from '@/components/pdlc/promotion-started'
import type { ApproveProdBlueprintResponse, BlueprintApprovalCardPayload } from '@/lib/api/pdlc-blueprints'
import { TOOLS_PATH, toolsAppPath } from '@/lib/tools/links'
import type { AppRollout } from '@/types/pdlc-build'
import { capital, connectedAppOf } from './blueprint-approval-words'

export function ConnectFirst({ card }: { readonly card: BlueprintApprovalCardPayload }) {
  const app = connectedAppOf(card.connector_action)
  const name = app ? capital(app) : 'The app this automation uses'
  return (
    <div role="alert" data-testid="blueprint-connect-app-warning" className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
      <p className="min-w-0">
        {name} is not connected here with permission to act, so this automation cannot be turned on yet. Connect it under{' '}
        <Link href={app ? toolsAppPath(app) : TOOLS_PATH} className="underline underline-offset-2">
          Tools & Integrations
        </Link>
        , then choose Check again.
      </p>
    </div>
  )
}

/** What an approval made, for engineers: it goes with the build's own codes. */
export function codesOfApproval(result: ApproveProdBlueprintResponse): readonly NamedCode[] {
  return [
    { name: 'Approval number', value: String(result.approval_grant_id) },
    { name: 'Workflow', value: result.prod_workflow_id },
    { name: 'Secret fingerprint', value: result.secret_fingerprint_sha256 },
  ]
}

/** `rollout` is the one the person said yes to: an automation that is on has none any more. */
export function Approved({ result, rollout }: { readonly result: ApproveProdBlueprintResponse; readonly rollout: AppRollout | null }) {
  return (
    <div role="status" data-testid="blueprint-approved-status" className="flex items-start gap-2 rounded-lg border border-success/40 bg-success/10 p-3 text-xs text-foreground">
      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-success" aria-hidden="true" />
      <div className="min-w-0 space-y-0.5">
        {result.renewed ? (
          <p>The automation was on already. Its approval was renewed, and nothing new was deployed.</p>
        ) : (
          <>
            <p>The automation is on in production.</p>
            <p><PromotionStarted envName="prod" rollout={rollout} pullRequest={result.promotion?.gitops_pr_url} /></p>
          </>
        )}
      </div>
    </div>
  )
}
