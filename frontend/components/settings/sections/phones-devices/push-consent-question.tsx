'use client'

/**
 * PRD-266 US-019a (D21, K13) — the question "Pair a phone" asks once on a local or enterprise install, before its
 * first code: may this install send notifications to phones through Expo's push service? Yes or Not now; either
 * answer is saved (PUT /api/v1/mobile/push-consent), then the code is minted. hooks/use-push-consent.ts decides
 * when it shows; the operator can change the answer later on the card "For the whole install"
 * (push-consent-card.tsx).
 */
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'

import { ANSWER_FAILED, NOT_NOW, PUSH_CONSENT_EXPLAINED, PUSH_CONSENT_QUESTION, YES } from './copy'

interface PushConsentQuestionProps {
  readonly saving: boolean
  readonly failed: boolean
  readonly onAnswer: (agreed: boolean) => void
}

export function PushConsentQuestion({ saving, failed, onAnswer }: PushConsentQuestionProps) {
  return (
    <div role="group" aria-labelledby="push-consent-question" className="flex flex-col gap-2 rounded-lg border border-border bg-secondary/40 p-3.5">
      <p id="push-consent-question" className="m-0 text-sm font-medium text-foreground">{PUSH_CONSENT_QUESTION}</p>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{PUSH_CONSENT_EXPLAINED}</p>
      <div className="flex items-center gap-2">
        <Button type="button" className={PART_BUTTON} onClick={() => onAnswer(true)} disabled={saving}>{YES}</Button>
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => onAnswer(false)} disabled={saving}>
          {NOT_NOW}
        </Button>
        {saving && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" aria-hidden="true" />}
      </div>
      {failed && <p role="alert" className="m-0 text-[12.5px] text-destructive">{ANSWER_FAILED}</p>}
    </div>
  )
}
