'use client'

/**
 * PRD-287 §4.8 (D12, US-502) — the key card under Auto's reply, one for each provider it asked the person to add a key
 * for (`platform_show_key_card`: the reply's live `modelKeys`, else its saved `model_key@1` parts,
 * lib/chat/turn-parts.ts), in order. Each is the one shared key card (components/models/key-card), fixed to the part's
 * provider, with the part's reason as its line of context, in every edition.
 *
 * - Who may add a key is the model popup's rule (`useKeyPermission`): an owner or admin gets the form; anyone else reads
 *   "Ask an owner or admin to add a key for <label>."; where the install keeps keys to itself (D14) the card says the
 *   install's administrator sets the keys. No form in either.
 * - A reply reloaded from history draws its cards again. Once the provider has a key that works, its card says so, with
 *   no form. That comes from the catalogue's providers block, read once for the group through the Models tab's own read
 *   (`useModelsSummary`, one shared cache that every key save refreshes): no new read, none per card. While that read
 *   is loading it is not known whether the provider has a working key, so the card says it is checking and draws no
 *   form; a read that failed draws the form (a failed read must not stop a person adding a key).
 *
 * The part never carries a key, and the key typed into a card never leaves the card's form but in its one save.
 */
import { useMemo } from 'react'

import { KEY_CARD_TEST_ID, KeyCard } from '@/components/models/key-card/key-card'
import { CHECKING_WHO_ADDS_KEYS, askForKeyFor, installSetsKeys, keyWorks } from '@/components/models/key-card/key-card-copy'
import { KeyCardNotice } from '@/components/models/key-card/key-card-frame'
import { addKeyFor } from '@/components/models/model-copy'
import { useKeyPermission } from '@/components/models/use-key-permission'
import type { KeyPermission } from '@/components/models/use-key-permission'
import { useModelsSummary } from '@/components/settings/models/use-models-summary'
import type { TurnModelKey } from '@/types'

/** The avatar's width and gap (w-8 + space-x-3), so a card lines up with the message's bubble. */
const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'
/** A provider group's `key_state` when the workspace's own key for it works. */
const KEY_WORKS = 'works'

export interface ThreadModelKeysProps {
  readonly keys: readonly TurnModelKey[]
  /** The wrapper's class: by default Studio's, lined up with the message's bubble (a theme's ReplyExtras passes its own). */
  readonly className?: string
}

export interface Notice {
  kind: string
  title: string
  line: string
}

/** What a card shows instead of its form, or null when it shows the form. */
export function noticeFor(key: TurnModelKey, permission: KeyPermission, works: boolean, workKnown = true): Notice | null {
  if (works && permission !== 'yes') return { kind: 'works', title: key.label, line: keyWorks(key.label) }
  const title = addKeyFor(key.label)
  if (permission === 'install') return { kind: 'install', title, line: installSetsKeys(key.label) }
  if (permission === 'no') return { kind: 'ask', title, line: askForKeyFor(key.label) }
  if (permission === 'unknown' || !workKnown) return { kind: 'checking', title, line: CHECKING_WHO_ADDS_KEYS }
  return null
}

/** The providers whose workspace key works, from the catalogue's providers block. */
function useWorkingKeys(): { working: ReadonlySet<string>; known: boolean } {
  const { answer, loading } = useModelsSummary()
  const groups = answer?.provider_groups
  const working = useMemo(
    () => new Set((groups ?? []).filter((group) => group.key_state === KEY_WORKS).map((group) => group.provider)),
    [groups],
  )
  return { working, known: !loading }
}

function ModelKeyCards({ keys, className }: Required<ThreadModelKeysProps>) {
  const permission = useKeyPermission()
  const { working, known } = useWorkingKeys()
  return (
    <div className={className} data-testid="thread-model-keys">
      {keys.map((key) => {
        const works = working.has(key.provider)
        const notice = noticeFor(key, permission, works, known)
        return notice ? (
          <KeyCardNotice key={key.provider} testIdPrefix={KEY_CARD_TEST_ID} provider={key.provider} {...notice} />
        ) : (
          <KeyCard key={key.provider} provider={key.provider} label={key.label} reason={key.reason}
            needsAddress={key.needsAddress} hasWorkingKey={works} />
        )
      })}
    </div>
  )
}

/** A key card for each provider the reply asked a key for, lined up with its bubble; nothing when it asked for none. */
export function ThreadModelKeys({ keys, className = ALIGNED_CLASS }: ThreadModelKeysProps) {
  if (keys.length === 0) return null
  return <ModelKeyCards keys={keys} className={className} />
}
