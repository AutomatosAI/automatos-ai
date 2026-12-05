'use client'

/**
 * PRD-293 US-403 — what Settings → Phones & devices reads, through the PRD-266 hooks (apiClient only).
 *
 * - **The list** is the section's first read. A list the route refused (403: no person stands behind this
 *   sign-in) is an answer, drawn as such; any other failure is a failed load, with Retry.
 * - **Pairing:** whether this person may pair here (the discovery document; local in paired mode, or enterprise
 *   while the install lets people pair), the one-time code and its countdown, and the Expo question asked once
 *   before the first code (hooks/use-push-consent.ts). While a code is live the list is read again every few
 *   seconds, so the phone or browser that pairs with it appears.
 */
import { useCountdown } from '@/hooks/use-countdown'
import { useMintPairingCode, useMobileDevices, usePairingMode } from '@/hooks/use-mobile-devices'
import type { MobileDevice, PairingCode } from '@/hooks/use-mobile-devices'
import { useAskOnceBeforePairing } from '@/hooks/use-push-consent'
import type { PairingQuestion } from '@/hooks/use-push-consent'
import type { ApiHttpError } from '@/lib/api-client'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'

import { FAILED_DETAIL, MINT_FAILED } from './copy'

/** How often the list is read while a pairing code is live. */
export const LIVE_CODE_REFRESH_MS = 5000
const FORBIDDEN = 403
/** What the frame is given in place of a list the route refused: an answer, not a failure. */
const REFUSED_ANSWER = Object.freeze({ refused: true })

export interface DevicesRead {
  readonly read: SectionRead
  /** Undefined until read, and when refused. */
  readonly devices: readonly MobileDevice[] | undefined
  readonly refused: boolean
}

export function useDevicesRead(refreshMs: number | undefined): DevicesRead {
  const list = useMobileDevices(refreshMs)
  const refused = (list.error as ApiHttpError | null)?.status === FORBIDDEN
  const answer = refused ? REFUSED_ANSWER : list.data
  const read = sectionReadOf(
    [{ data: answer, isError: list.isError, isFetching: list.isFetching, refetch: list.refetch }],
    FAILED_DETAIL,
  )
  return { read, devices: refused ? undefined : list.data, refused }
}

export interface Pairing {
  /** This person may pair a phone here. */
  readonly paired: boolean
  /** The web address another browser opens (local in paired mode only). */
  readonly webUrl: string | null
  readonly code: PairingCode | undefined
  /** Whole seconds the code has left; null with no code. */
  readonly secondsLeft: number | null
  readonly codeLive: boolean
  readonly minting: boolean
  /** Why the last code was not made, in words; null when it was. */
  readonly error: string | null
  readonly question: PairingQuestion
}

/** The mint's failure as the card says it: the server's own words when it gave some. */
function mintError(error: unknown): string | null {
  if (!error) return null
  return error instanceof Error && error.message ? `${MINT_FAILED}: ${error.message}` : `${MINT_FAILED}.`
}

export function usePairing(): Pairing {
  const { paired, webUrl } = usePairingMode()
  const mint = useMintPairingCode()
  const question = useAskOnceBeforePairing(() => mint.mutate())
  const secondsLeft = useCountdown(mint.data?.expires_at)
  return {
    paired,
    webUrl,
    code: mint.data,
    secondsLeft,
    codeLive: secondsLeft !== null && secondsLeft > 0,
    minting: mint.isLoading || question.waiting || question.saving,
    error: mintError(mint.error),
    question,
  }
}
