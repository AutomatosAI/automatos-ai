'use client'

/**
 * PRD-315 5.6 — the one setup, key or credit card above the chat's message box. They used to float over the
 * conversation, each on its own; now the one that blocks the person most shows, and the next shows once it is done
 * or closed:
 *
 *   1. credits used up: nothing runs until it is solved (the last send's refusal says so);
 *   2. no model key at all, on a self-hosted install: nothing answers;
 *   3. a key of one's own to go on after setup (the powerup stage);
 *   4. an app Auto needs before it can go on building the workspace (the building stage);
 *   5. credits running low;
 *   6. the checklist of what is left to set up.
 *
 * Each card still decides for itself whether it has something to say, and is closed as it always was.
 */
import { FirstRunNudge } from '@/components/local/first-run-nudge'
import { useWorkspace } from '@/components/workspace-provider'
import { CREDITS_EXHAUSTED_CODE } from '@/lib/credits'

import { LowCreditsBanner } from './low-credits-banner'
import { OnboardingConnectCards } from './onboarding-connect-cards'
import { PowerUpCard } from './power-up-card'
import { SetupChecklistCard } from './setup-checklist-card'
import { TrialExhaustedBanner } from './trial-exhausted-banner'

export interface FirstRunCardProps {
  /** The code the last send was refused with, if it was. */
  readonly errorCode?: string | null
}

export function FirstRunCard({ errorCode }: FirstRunCardProps) {
  const { workspace } = useWorkspace()
  const stage = workspace?.onboarding?.stage

  if (errorCode === CREDITS_EXHAUSTED_CODE) return <TrialExhaustedBanner errorCode={errorCode} />

  const checklist = stage === 'completed' ? <SetupChecklistCard /> : null
  const lowCredits = <LowCreditsBanner errorCode={errorCode} className="w-full max-w-lg shadow-sm" otherwise={checklist} />
  const setup = stage === 'powerup' ? <PowerUpCard /> : <OnboardingConnectCards otherwise={lowCredits} />
  return <FirstRunNudge floating={false} otherwise={setup} />
}
