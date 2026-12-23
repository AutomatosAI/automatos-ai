'use client'

/**
 * PRD-293 US-403 (§4.1, §4.2, §4.9) — Settings → Phones & devices (You, everyone's, for their own devices), in the
 * list shape, on the section frame.
 *
 * - **Main column:** the devices (PRD-266 US-005c, US-019b): each with its facts, the push switch on the caller's
 *   own active phone, and Revoke; the person's approval keys, where changes are signed (PRD-316); "Pair a phone" where this person may pair here (local in paired mode; enterprise
 *   while the install lets people pair, PRD-277 US-601); and, for the operator of a local or enterprise install,
 *   the card "For the whole install" with the answer on Expo's push service (US-019a).
 * - **Side column:** "Pair a browser", on a local install in paired mode only.
 *
 * Every change here saves at once (a switch, Revoke, a code), so the frame has no areas and draws no Save bar.
 * The list is the first read: while it is out the loading shape shows, and a failed read is the failed card with
 * Retry. A change that waits for a signature links to `#approval-keys`.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { isLocal } from '@/lib/auth-edition'
import { isEnterprise } from '@/lib/edition-name'

import { ApprovalKeysCard } from './approval-keys-card'
import { DeviceListCard } from './device-list-card'
import { PairBrowserCard } from './pair-browser-card'
import { PairPhoneCard } from './pair-phone-card'
import { PushConsentCard } from './push-consent-card'
import { LIVE_CODE_REFRESH_MS, useDevicesRead, usePairing } from './use-phones-read'

const LOADING_CARDS: LoadingCards = { main: 2, side: 0 }
/** The editions whose push needs the operator's answer: a hosted install always pushes through Expo. */
const ASKS_FOR_CONSENT = isLocal || isEnterprise

export function PhonesDevicesSection({ isOperator, readOnly }: SectionBodyProps) {
  const pairing = usePairing()
  const list = useDevicesRead(pairing.codeLive ? LIVE_CODE_REFRESH_MS : undefined)
  const browsersPair = isLocal && pairing.paired
  return (
    <SectionFrame
      section="phones-devices" readOnly={readOnly} read={list.read} loadingCards={LOADING_CARDS}
      main={(
        <>
          <DeviceListCard devices={list.devices} refused={list.refused} readOnly={readOnly} withBrowsers={isLocal} />
          <ApprovalKeysCard readOnly={readOnly} />
          {pairing.paired && !readOnly && <PairPhoneCard pairing={pairing} />}
          {isOperator && ASKS_FOR_CONSENT && <PushConsentCard readOnly={readOnly} />}
        </>
      )}
      side={browsersPair ? <PairBrowserCard webUrl={pairing.webUrl} /> : undefined}
    />
  )
}
