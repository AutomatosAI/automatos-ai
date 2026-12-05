'use client'

/**
 * PRD-266 US-019a (D21, K13), PRD-277 US-601, PRD-293 §4.1 and §4.9 — the operator's card "For the whole install"
 * on Phones & devices, on a local or an enterprise install (a hosted install always pushes through Expo): the
 * answer to "Send notifications through Expo's push service?" as a switch that saves at once. It reads GET
 * /api/v1/mobile/push-consent and writes PUT; the answer is install-wide and discovery's push.expo follows it.
 *
 * While the answer is read the row says so; an answer that cannot be read is never shown as "Off". A route that
 * refuses this person (403: in enterprise, only an install admin signed in to Automatos decides it) locks the
 * row, saying who can change it. In enterprise the answer needs a fresh sign-in, and a step-up refusal sends the
 * browser to sign in again (hooks/use-push-consent.ts); that is not shown as a refusal.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { isConsentForbidden, useAnswerPushConsent, usePushConsent } from '@/hooks/use-push-consent'

import {
  ANSWER_FAILED, CONSENT_LINE, CONSENT_READING, CONSENT_REFUSED, CONSENT_TITLE, CONSENT_UNREADABLE,
  PUSH_CONSENT_EXPLAINED, PUSH_CONSENT_SWITCH_LABEL,
} from './copy'

const ROW_TEST_ID = 'push-consent-row'

interface ConsentRowProps {
  readonly readOnly: boolean
  readonly onSave: (agreed: boolean) => Promise<void>
}

function ConsentRow({ readOnly, onSave }: ConsentRowProps) {
  const consent = usePushConsent()
  const row = { label: PUSH_CONSENT_SWITCH_LABEL, help: PUSH_CONSENT_EXPLAINED, testId: ROW_TEST_ID }
  if (isConsentForbidden(consent.error)) return <SettingRow {...row} lockedReason={CONSENT_REFUSED} />
  if (consent.data) {
    return <SwitchRow {...row} checked={consent.data.agreed} readOnly={readOnly} onSave={onSave} refusedWords={ANSWER_FAILED} />
  }
  if (consent.isError) {
    return (
      <SettingRow {...row}>
        <p role="alert" className="m-0 text-[12.5px] leading-normal text-destructive">{CONSENT_UNREADABLE}</p>
      </SettingRow>
    )
  }
  return <SettingRow {...row} control={<span className="text-[12.5px] text-muted-foreground">{CONSENT_READING}</span>} />
}

export function PushConsentCard({ readOnly }: { readonly readOnly: boolean }) {
  const answer = useAnswerPushConsent()
  const save = async (agreed: boolean) => { await answer.mutateAsync(agreed) }
  return (
    <InstallCard alwaysOpen title={CONSENT_TITLE} description={CONSENT_LINE} testId="push-consent">
      <ConsentRow readOnly={readOnly} onSave={save} />
    </InstallCard>
  )
}
