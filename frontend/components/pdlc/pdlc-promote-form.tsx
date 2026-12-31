'use client'

/**
 * Promote one environment (PRD-326 Wave 1, US-104): the build the server offers, in plain words, and one button. Where an approval is
 * needed the button asks for it first, waits, and then promotes the build that was approved.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { sayTime } from '@/components/workflow-engine/say'
import {
  promotePdlcEnvironment,
  type PdlcAppEnvironment,
  type PdlcPromoteRequest,
  type PdlcPromotionApproval,
} from '@/lib/api/pdlc-environments'
import type { FoundBuild } from '@/types/pdlc-build'
import { BuildByHand, BuildInWords, NoBuildYet, type TypedBuild } from './build-to-approve'

const WHERE_APPROVED = 'Someone who may approve can say yes in the Command Center, under Governance, Approvals.'

function requestOf(build: FoundBuild): PdlcPromoteRequest {
  return {
    image_digest: build.image_digest,
    commit_sha: build.commit_sha,
    ...(build.source_run_id ? { source_run_id: build.source_run_id } : {}),
    ...(build.release_id ? { release_id: build.release_id } : {}),
  }
}

function typedRequestOf(typed: TypedBuild, needsApproval: boolean): PdlcPromoteRequest {
  const grant = Number(typed.grantId)
  return {
    image_digest: typed.imageDigest,
    commit_sha: typed.commitSha,
    ...(typed.sourceRunId ? { source_run_id: typed.sourceRunId } : {}),
    ...(typed.grantId ? { approval_grant_id: grant } : needsApproval ? { request_approval: true as const } : {}),
  }
}

interface NextStep {
  readonly says: string | null
  readonly button: string
  /** What the button adds to the build. Null: there is nothing for this person to press now. */
  readonly sends: Partial<PdlcPromoteRequest> | null
  readonly checkAgain: boolean
}

function nextStep(envName: string, approval: PdlcPromotionApproval): NextStep {
  const promote = `Promote to ${envName}`
  if (!approval.needed) return { says: null, button: promote, sends: {}, checkAgain: false }
  const grantId = approval.approval_grant_id
  if (approval.state === 'granted' && grantId) {
    const until = approval.expires_at ? ` The approval lasts until ${sayTime(approval.expires_at)}.` : ''
    return { says: `This build is approved for ${envName}.${until}`, button: promote, sends: { approval_grant_id: grantId }, checkAgain: false }
  }
  if (approval.state === 'granted_for_someone_else') {
    return {
      says: `This build is approved for ${envName}. You asked for it or worked on the change, so somebody else has to promote it.`,
      button: promote, sends: null, checkAgain: false,
    }
  }
  if (approval.state === 'pending') return { says: WHERE_APPROVED, button: 'Waiting for approval', sends: null, checkAgain: true }
  if (approval.state === 'not_shown') {
    return { says: 'You may not see the approvals of this workspace. Ask an owner or admin to promote it.', button: promote, sends: null, checkAgain: false }
  }
  const somebodyElse = approval.needs_another_person
    ? ' It has to be approved and promoted by people who did not ask for it or work on the change.'
    : ''
  return {
    says: `${envName} needs an approval before anything goes there.${somebodyElse}`,
    button: 'Ask for approval', sends: { request_approval: true }, checkAgain: false,
  }
}

function OfferedBuild({
  appName, env, build, busy, onSend, onCheckAgain,
}: {
  readonly appName: string
  readonly env: PdlcAppEnvironment
  readonly build: FoundBuild
  readonly busy: boolean
  readonly onSend: (request: PdlcPromoteRequest) => void
  readonly onCheckAgain: () => void
}) {
  const step = nextStep(env.env_name, env.promotion_offer?.approval ?? { needed: env.require_human_approval, state: 'none' })
  return (
    <div className="space-y-2">
      <BuildInWords appName={appName} build={build} />
      {env.last_deployed_digest === build.image_digest && (
        <p className="text-muted-foreground">This build is already the one in {env.env_name}.</p>
      )}
      {step.says && <p className="text-foreground">{step.says}</p>}
      <div className="flex flex-wrap gap-2">
        <Button
          type="button" size="sm" disabled={busy || step.sends === null}
          onClick={() => { if (step.sends) onSend({ ...requestOf(build), ...step.sends }) }}
        >
          {busy ? 'Working…' : step.button}
        </Button>
        {step.checkAgain && (
          <Button type="button" size="sm" variant="outline" disabled={busy} onClick={onCheckAgain}>Check again</Button>
        )}
      </div>
    </div>
  )
}

export interface PdlcPromoteFormProps {
  readonly appId: string
  readonly appName: string
  readonly env: PdlcAppEnvironment
  readonly onPromoted: (msg: string) => void
  /** The approval was asked for: the form stays, and shows that it waits. */
  readonly onAsked: (msg: string) => void
  readonly onCheckAgain: () => void
  readonly onCancel: () => void
}

export function PdlcPromoteForm({ appId, appName, env, onPromoted, onAsked, onCheckAgain, onCancel }: PdlcPromoteFormProps) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const build = env.promotion_offer?.build
  const needsApproval = env.promotion_offer?.approval.needed ?? env.require_human_approval

  const send = async (request: PdlcPromoteRequest) => {
    setBusy(true)
    setError(null)
    try {
      const answer = await promotePdlcEnvironment(appId, env.env_name, request)
      if (request.request_approval) {
        onAsked(`Approval asked for. ${WHERE_APPROVED}`)
        return
      }
      const link = 'gitops_pr_url' in answer && answer.gitops_pr_url ? ` (${answer.gitops_pr_url})` : ''
      onPromoted(`Promotion to ${env.env_name} started: ${answer.status}${link}.`)
    } catch (err) {
      setError(err instanceof Error ? err.message : `Could not promote to ${env.env_name}.`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div data-testid={`promote-form-${env.env_name}`} className="mt-2 space-y-2 border-t border-border pt-2">
      {build?.available ? (
        <OfferedBuild appName={appName} env={env} build={build} busy={busy} onSend={(request) => void send(request)} onCheckAgain={onCheckAgain} />
      ) : (
        <NoBuildYet reason={build?.reason} onCheckAgain={onCheckAgain} />
      )}
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
      <BuildByHand
        of={env.env_name} submitLabel={`Send these details for ${env.env_name}`} runRequired={needsApproval} withGrant={needsApproval}
        disabled={busy} onSubmit={(typed) => void send(typedRequestOf(typed, needsApproval))}
      />
      <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={onCancel}>Cancel</Button>
    </div>
  )
}
