'use client'

/**
 * PRD-268 §6.11.3 (US-W05) — Settings → Orchestrator, "What Auto depends on": so a quiet day never hides a broken
 * connection.
 *
 * The server's items come from useReadiness (GET /api/readiness); ReadinessList draws them with their glyph, word and
 * fix, and its Check again posts POST /api/readiness/check ("Checked a moment ago" when the server limits it). After
 * them come this browser's microphone and speech rows, which the server never claims. They come from the browser
 * support useVoice().available is made of (useBrowserVoiceSupport): /settings has no VoiceProvider, so useVoice()
 * would answer nothing available here, and `available.live` also folds in the workspace's plan.
 *
 * - Microphone: ready when this browser can capture audio (what an Auto Live call opens).
 * - Speech: ready when it has speech recognition and synthesis (what hold to talk needs): `available.quick`.
 * - Both are not checked only until the browser is read, after mount.
 *
 * PRD-315 1.9: it is one of the section's cards. Its line says "All ready", or how many need setup; it starts
 * closed when everything is ready and open when something is not, and a person can close it either way.
 *
 * There is no calendar row: no calendar is in v1 (§12-Q20), and neither the server nor this section adds one.
 * /settings is a host-owned route (HOST_OWNED_ROUTES), so the section is the host's under every theme.
 */
import { useMemo, useRef } from 'react'
import { CHECKING, READINESS_TITLE, ReadinessList } from '@/components/proactive/readiness-list'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening, CardsStart } from '@/components/settings/parts/use-card-state'
import { useReadiness } from '@/hooks/use-readiness'
import type { Readiness, ReadinessItem, ReadinessState } from '@/lib/proactive/types'
import { type BrowserVoiceSupport, useBrowserVoiceSupport } from '@/lib/voice/host/use-voice-availability'

export const MICROPHONE_LABEL = 'Microphone'
export const SPEECH_LABEL = 'Speech'

/** The browser rows' details: the client's own words, since the server never sees this browser. */
export const BROWSER_DETAILS = Object.freeze({
  checking: 'Still checking this browser.',
  microphoneReady: 'This browser can open the microphone for voice.',
  microphoneMissing:
    "This browser can't open the microphone on this page. Voice needs a current Chrome, Edge or Safari, at an https or localhost address.",
  speechReady: "This browser can hear you and read Auto's replies aloud.",
  speechMissing: "This browser can't recognise speech, so hold to talk won't work here. Try a current Chrome, Edge or Safari.",
})

function browserItem(id: 'microphone' | 'speech', label: string, state: ReadinessState, detail: string): ReadinessItem {
  return { id, label, detail, state, needed_by: ['voice'] }
}

function microphoneItem({ read, capture }: BrowserVoiceSupport): ReadinessItem {
  if (!read) return browserItem('microphone', MICROPHONE_LABEL, 'not_checked', BROWSER_DETAILS.checking)
  return capture
    ? browserItem('microphone', MICROPHONE_LABEL, 'ready', BROWSER_DETAILS.microphoneReady)
    : browserItem('microphone', MICROPHONE_LABEL, 'needs_setup', BROWSER_DETAILS.microphoneMissing)
}

function speechItem({ read, quick }: BrowserVoiceSupport): ReadinessItem {
  if (!read) return browserItem('speech', SPEECH_LABEL, 'not_checked', BROWSER_DETAILS.checking)
  return quick
    ? browserItem('speech', SPEECH_LABEL, 'ready', BROWSER_DETAILS.speechReady)
    : browserItem('speech', SPEECH_LABEL, 'needs_setup', BROWSER_DETAILS.speechMissing)
}

/** This browser's microphone and speech rows; drawn after the server's items. */
export function browserReadinessItems(browser: BrowserVoiceSupport): readonly ReadinessItem[] {
  return [microphoneItem(browser), speechItem(browser)]
}

/** The words of the card's one line, open or closed. */
export const DEPENDS_ON_LINES = Object.freeze({
  allReady: 'All ready',
  notRead: 'Could not be read',
  needSetup: (count: number) => (count === 1 ? '1 needs setup' : `${count} need setup`),
  notChecked: (count: number) => `${count} not checked`,
})

/** The card's id while nothing in it needs a person: it starts closed. */
export const DEPENDS_ON_CARD_ID = 'depends-on'
const ATTENTION_PREFIX = `${DEPENDS_ON_CARD_ID}:`
/** What needs a person when the list itself could not be read. */
const READ_FAILED = 'read-failed'

/** How Auto's cards start: this one open while something needs setup or a check; every other card closed. */
export function autoCardStart(cardId: string): CardsStart {
  return cardId.startsWith(ATTENTION_PREFIX) ? 'open' : 'closed'
}

const needsAPerson = (item: ReadinessItem) => item.state === 'needs_setup' || item.state === 'not_checked'

/** "All ready", or how many need setup and how many were not checked. */
export function dependsOnLine(items: readonly ReadinessItem[]): string {
  const needSetup = items.filter((item) => item.state === 'needs_setup').length
  const notChecked = items.filter((item) => item.state === 'not_checked').length
  const parts = [
    ...(needSetup > 0 ? [DEPENDS_ON_LINES.needSetup(needSetup)] : []),
    ...(notChecked > 0 ? [DEPENDS_ON_LINES.notChecked(notChecked)] : []),
  ]
  return parts.length > 0 ? parts.join(', ') : DEPENDS_ON_LINES.allReady
}

/**
 * What needs a person, as the card's id: closing the card is remembered for these items, and a new one opens it
 * again. Once something needed a person the id stays for the visit, so the card does not shut on the person who
 * just put it right.
 */
function useCardId(attention: readonly string[]): string {
  const held = useRef(DEPENDS_ON_CARD_ID)
  if (attention.length > 0) held.current = `${ATTENTION_PREFIX}${[...attention].sort().join('+')}`
  return held.current
}

export interface WhatAutoDependsOnState {
  /** The card's id among the section's cards. */
  readonly cardId: string
  /** The card's one line. */
  readonly line: string
  readonly readiness: Readiness | undefined
  readonly error: unknown
  readonly clientItems: readonly ReadinessItem[]
}

/** The card's line and the items that need a person: neither is known until the server and the browser are read. */
function stateOf(readiness: Readiness | undefined, error: unknown, browserItems: readonly ReadinessItem[] | null) {
  if (readiness === undefined && error) return { line: DEPENDS_ON_LINES.notRead, attention: [READ_FAILED] }
  if (readiness === undefined || browserItems === null) return { line: CHECKING, attention: [] }
  const items = [...readiness.items, ...browserItems]
  return { line: dependsOnLine(items), attention: items.filter(needsAPerson).map((item) => item.id) }
}

/** What the card draws, and the id its opening is kept under. */
export function useWhatAutoDependsOn(): WhatAutoDependsOnState {
  const { data: readiness, error } = useReadiness()
  const browser = useBrowserVoiceSupport()
  const clientItems = useMemo(() => browserReadinessItems(browser), [browser])
  const { line, attention } = stateOf(readiness, error, browser.read ? clientItems : null)
  return { cardId: useCardId(attention), line, readiness, error, clientItems }
}

export interface WhatAutoDependsOnProps {
  readonly state: WhatAutoDependsOnState
  readonly opening: CardOpening
}

/** What Auto depends on: the server's items, this browser's microphone and speech, and Check again, in one card. */
export function WhatAutoDependsOn({ state, opening }: WhatAutoDependsOnProps) {
  return (
    <SettingsCard title={READINESS_TITLE} description={state.line} summary={state.line} testId="what-auto-depends-on" {...opening}>
      <ReadinessList readiness={state.readiness} error={state.error} clientItems={state.clientItems} framed={false} className="pb-1" />
    </SettingsCard>
  )
}
