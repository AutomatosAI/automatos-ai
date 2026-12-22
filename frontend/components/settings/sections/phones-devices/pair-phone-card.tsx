'use client'

/**
 * PRD-266 US-005c, US-019a; PRD-277 US-601 — "Pair a phone", drawn where this person may pair here: a local
 * install in paired mode, or an enterprise install that lets people pair (the discovery document says which). Get
 * a pairing code mints a one-time code (POST /api/v1/mobile/pairing-codes) that pairs a phone, or on a local
 * install another browser, to the person, in this workspace. Before the first code on an install whose operator
 * never answered the Expo question, the card asks it; the code is minted once it is answered. A refused mint says
 * why, in the server's words when it gave some.
 */
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'

import { GETTING_CODE, GET_CODE, GET_NEW_CODE, PAIR_PHONE_LINE, PAIR_PHONE_TITLE } from './copy'
import { LiveCode } from './pair-phone-code'
import { PushConsentQuestion } from './push-consent-question'
import type { Pairing } from './use-phones-read'

function MintLabel({ pairing }: { readonly pairing: Pairing }) {
  if (!pairing.minting) return <>{pairing.code ? GET_NEW_CODE : GET_CODE}</>
  return (
    <>
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
      {GETTING_CODE}
    </>
  )
}

export function PairPhoneCard({ pairing }: { readonly pairing: Pairing }) {
  const { question, code, secondsLeft } = pairing
  return (
    <SettingsCard alwaysOpen title={PAIR_PHONE_TITLE} description={PAIR_PHONE_LINE} testId="pair-phone">
      <div className="flex flex-col gap-3 py-4">
        <div className="flex">
          <Button type="button" className={PART_BUTTON} onClick={question.start} disabled={pairing.minting}>
            <MintLabel pairing={pairing} />
          </Button>
        </div>
        {question.asking && (
          <PushConsentQuestion saving={question.saving} failed={question.failed} onAnswer={question.reply} />
        )}
        {pairing.error !== null && <p role="alert" className="m-0 text-[12.5px] text-destructive">{pairing.error}</p>}
        {code && secondsLeft !== null && <LiveCode pairing={code} secondsLeft={secondsLeft} />}
      </div>
    </SettingsCard>
  )
}
