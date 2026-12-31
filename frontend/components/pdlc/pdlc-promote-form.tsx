'use client'

/**
 * Promote one environment (PRD-326 Wave 1, US-104): the build the server offers, in plain words, and one button. Where an approval is
 * needed the button asks for it first, waits, and then promotes the build that was approved.
 */
import { useState, type ReactNode } from 'react'

import { ErrorNote, type ErrorNoteText, LoadFailedNote } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { sayTime } from '@/components/workflow-engine/say'
import {
  promotePdlcEnvironment,
  type PdlcAppEnvironment,
  type PdlcPromoteRequest,
  type PdlcPromotionApprovalState,
  type PdlcPromotionOffer,
} from '@/lib/api/pdlc-environments'
import { errorText } from '@/lib/error-text'
import type { FoundBuild } from '@/types/pdlc-build'
import { BuildByHand, BuildDetails, BuildInWords, CheckAgain, NoBuildYet, WRAPPING_BUTTON, type TypedBuild } from './build-to-approve'
import { PromotionStarted } from './promotion-started'

const SOMEBODY_ELSE = 'It has to be somebody who did not ask for it or work on the change.'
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
}

/** Why the approval has to be asked for: there was none, or the last one does not count. */
function whyAsk(envName: string, state: PdlcPromotionApprovalState, twoPeople: boolean): string {
  switch (state) {
    case 'expired':
      return `The last approval of this build for ${envName} ran out. Ask for a new one.`
    case 'used':
      return `The last approval of this build for ${envName} was used already, and each one counts once. Ask for a new one.`
    case 'given_by_an_asker':
      return 'This build was approved by somebody who asked for it or worked on the change. This workspace wants a second person, so that yes does not count. Ask for a new one.'
    default:
      return `${envName} needs an approval before anything goes there.${
        twoPeople ? ' It has to be approved and promoted by people who did not ask for it or work on the change.' : ''
      }`
  }
}

const whoAnswers = ({ needs_another_person }: PdlcPromotionOffer['approval']) =>
  needs_another_person ? `${WHERE_APPROVED} ${SOMEBODY_ELSE}` : WHERE_APPROVED

function nextStep(envName: string, { approval, viewer }: PdlcPromotionOffer): NextStep {
  const promote = `Promote to ${envName}`
  if (approval.needed && approval.state === 'pending') return { says: whoAnswers(approval), button: 'Waiting for approval', sends: null }
  const readyToPromote = !approval.needed || approval.state === 'granted' || approval.state === 'not_shown'
  if (!readyToPromote) {
    const says = whyAsk(envName, approval.state, Boolean(approval.needs_another_person))
    return {
      says: viewer.may_ask ? says : `${says} ${viewer.reason ?? ''}`.trim(),
      button: 'Ask for approval', sends: viewer.may_ask ? { request_approval: true } : null,
    }
  }
  if (!viewer.may_promote) return { says: viewer.reason, button: promote, sends: null }
  if (!approval.needed) return { says: null, button: promote, sends: {} }
  if (!approval.approval_grant_id) {
    return { says: 'You may not see the approvals of this workspace. Ask an owner or admin to promote it.', button: promote, sends: null }
  }
  const until = approval.expires_at ? ` The approval lasts until ${sayTime(approval.expires_at)}.` : ''
  return { says: `This build is approved for ${envName}.${until}`, button: promote, sends: { approval_grant_id: approval.approval_grant_id } }
}

function OfferedBuild({ appName, env, offer, build, busy, held, onSend }: {
  readonly appName: string
  readonly env: PdlcAppEnvironment
  readonly offer: PdlcPromotionOffer
  readonly build: FoundBuild
  readonly busy: boolean
  readonly held: boolean
  readonly onSend: (request: PdlcPromoteRequest) => void
}) {
  const step = nextStep(env.env_name, offer)
  return (
    <div className="space-y-2">
      <div role="status" className="space-y-2">
        <BuildInWords appName={appName} build={build} />
        {env.last_deployed_digest === build.image_digest && (
          <p className="text-muted-foreground">This build is already the one in {env.env_name}.</p>
        )}
        <p className="text-foreground">{offer.rollout_says}</p>
        {step.says && <p className="text-foreground">{step.says}</p>}
      </div>
      <BuildDetails build={build} />
      <Button
        type="button" size="sm" className={WRAPPING_BUTTON} disabled={busy || held || step.sends === null}
        onClick={() => { if (step.sends) onSend({ ...requestOf(build), ...step.sends }) }}
      >
        {busy ? 'Working…' : step.button}
      </Button>
    </div>
  )
}

export interface PdlcPromoteFormProps {
  readonly appId: string
  readonly appName: string
  readonly env: PdlcAppEnvironment
  readonly checking: boolean
  /** The last look failed: what is on screen is what it was before. */
  readonly loadError: ErrorNoteText | null
  readonly onPromoted: (msg: ReactNode) => void
  /** The approval was asked for: the form stays, and shows that it waits. Done once the newest state is on screen. */
  readonly onAsked: (msg: string) => Promise<void>
  readonly onCheckAgain: () => Promise<void>
  readonly onCancel: () => void
}

export function PdlcPromoteForm(props: PdlcPromoteFormProps) {
  const { appId, appName, env, checking, loadError, onPromoted, onAsked, onCheckAgain, onCancel } = props
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorNoteText | null>(null)
  const offer = env.promotion_offer
  const needsApproval = offer?.approval.needed ?? env.require_human_approval
  const held = checking || loadError !== null // nothing is sent on an offer that the newest look did not confirm

  const send = async (request: PdlcPromoteRequest) => {
    setBusy(true)
    setError(null)
    try {
      const answer = await promotePdlcEnvironment(appId, env.env_name, request)
      if (request.request_approval) {
        await onAsked(`Approval asked for. ${offer ? whoAnswers(offer.approval) : WHERE_APPROVED}`)
        return
      }
      const pullRequest = 'gitops_pr_url' in answer ? answer.gitops_pr_url : null
      onPromoted(<PromotionStarted envName={env.env_name} rollout={offer?.rollout} pullRequest={pullRequest} />)
    } catch (err) {
      setError(errorText(err, `Could not promote to ${env.env_name}.`))
      void onCheckAgain() // what was refused is out of date: the newest state, next to why it was refused
    } finally {
      setBusy(false)
    }
  }
  const look = () => {
    setError(null)
    void onCheckAgain()
  }

  const refusal = typeof error === 'string' ? error : error?.message
  // The newest look can give the same reason in place of the build: it is said once.
  const saidAbove = offer?.build.available === false && offer.build.reason === refusal

  return (
    <div data-testid={`promote-form-${env.env_name}`} className="mt-2 space-y-2 border-t border-border pt-2">
      {offer?.build.available ? (
        <OfferedBuild appName={appName} env={env} offer={offer} build={offer.build} busy={busy} held={held} onSend={(request) => void send(request)} />
      ) : (
        <div role="status"><NoBuildYet reason={offer?.build.available === false ? offer.build.reason : null} /></div>
      )}
      {!saidAbove && <ErrorNote error={error} />}
      <LoadFailedNote error={loadError} loading={checking} onRetry={look} />
      <BuildByHand
        of={env.env_name} submitLabel="Send these details" runRequired={needsApproval} withGrant={needsApproval}
        busy={busy} held={held} onSubmit={(typed) => void send(typedRequestOf(typed, needsApproval))}
      />
      <div className="flex flex-wrap gap-2">
        {!loadError && <CheckAgain checking={checking} disabled={busy} onCheckAgain={look} />}
        <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={onCancel}>Cancel</Button>
      </div>
    </div>
  )
}
