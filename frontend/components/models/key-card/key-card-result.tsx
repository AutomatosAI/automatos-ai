'use client'

/**
 * PRD-287 §4.8 (D12, R16) — what the key card shows once a save answered: a key that passed reads the provider's
 * check, then the save's follow-up (`KeyFollowUp`: Auto moved, or why it still needs a model; the agents that still
 * cannot run, with "Move them too"), as every key form shows it. A refused key, or a save that failed, reads the
 * provider's (or the server's) own words, and the form stays.
 */
import { AlertCircle, CheckCircle2 } from 'lucide-react'

import { KeyFollowUp } from '@/components/settings/models/agents/key-follow-up'
import { hasFollowUp } from '@/components/settings/models/agents/key-follow-up-view'
import { cn } from '@/lib/utils'
import type { KeyCardOutcome } from './use-key-card-save'

export interface KeyCardResultProps {
  outcome: KeyCardOutcome
  /** A line under a pass (onboarding's "Your full model catalog is unlocked."); none when null. */
  passedNote: string | null
  testIdPrefix: string
}

const PASSED_CLASS = 'border-success/30 bg-success/10 text-success'
const REFUSED_CLASS = 'border-destructive/30 bg-destructive/10 text-destructive'

export function KeyCardResult({ outcome, passedNote, testIdPrefix }: KeyCardResultProps) {
  const Icon = outcome.ok ? CheckCircle2 : AlertCircle
  return (
    <>
      <div
        data-testid={`${testIdPrefix}-result`}
        data-outcome={outcome.ok ? 'passed' : 'refused'}
        role={outcome.ok ? 'status' : 'alert'}
        className={cn('rounded-md border p-2.5 text-xs', outcome.ok ? PASSED_CLASS : REFUSED_CLASS)}
      >
        <div className="flex items-start gap-1.5">
          <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <div>
            <p>{outcome.message}</p>
            {outcome.ok && passedNote && <p className="mt-1 text-foreground">{passedNote}</p>}
          </div>
        </div>
      </div>
      {outcome.answer && hasFollowUp(outcome.answer) && <KeyFollowUp answer={outcome.answer} />}
    </>
  )
}
