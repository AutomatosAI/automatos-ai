'use client'

/**
 * PRD-287 §4.8 (D12, US-502) — the one key card: onboarding's power-up, the trial-ended banner and the card Auto
 * draws in chat all draw this, in every edition. A caller that exists in one edition only gates itself
 * (onboarding/power-up-card.tsx); the card does not.
 *
 * - Told a provider (Auto's `model_key@1` part), it is the masked key entry for that provider, with the part's
 *   reason as its one line of context. Not told one (onboarding, the banner), it is the power-up: OpenRouter
 *   recommended, the other providers beneath it, Settings and "Maybe later".
 * - It saves through the shared `useAddApiKey` (`POST /api/keys`), so every read a key changes is refreshed. A key
 *   that passed shows the provider's check and the save's follow-up in place of the form; a refused key keeps the
 *   form, with the provider's own words.
 * - Told the provider already has a key that works, it says so, with no form, until it has saved one itself.
 *
 * The key lives only in the form's state (key-card-form.tsx) and the one request body.
 */
import { useState } from 'react'
import Link from 'next/link'

import { addKeyFor } from '@/components/models/model-copy'
import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { providerLabel, useProviderRegistry } from '@/hooks/use-provider-registry'
import {
  CATALOG_UNLOCKED, CONNECT_YOUR_KEY, KEEP_AUTO_RUNNING, MAYBE_LATER, PREFER_SETTINGS, RECOMMENDED_LABEL,
  RECOMMENDED_PROVIDER, SETTINGS_HREF, keyWorks,
} from './key-card-copy'
import { KeyCardFrame, KeyCardHeader, KeyCardNotice } from './key-card-frame'
import { KeyCardForm } from './key-card-form'
import { KeyCardResult } from './key-card-result'
import { OpenRouterRecommendation, OtherProviders } from './provider-picker'
import { useKeyCardSave } from './use-key-card-save'

export const KEY_CARD_TEST_ID = 'model-key'

export interface KeyCardProps {
  /** The provider the key is for; left out, the person picks one (OpenRouter first), as onboarding does. */
  provider?: string
  /** The provider's name as shown; the registry's label when left out. */
  label?: string
  /** One line of context under the title (Auto's reason); none when null or left out. */
  reason?: string | null
  /** The provider's key is saved with an address (Azure OpenAI, your own model server). */
  needsAddress?: boolean
  /** The provider already has a key that works: the card says so, with no form, unless it saved one itself. */
  hasWorkingKey?: boolean
  /** Runs after a save whose key passed (onboarding reads the workspace again). */
  onSaved?: (saved: ApiKeyOut) => void
  /** Draws the close button and "Maybe later"; the card hides on either. */
  dismissible?: boolean
  /** The prefix of the card's test ids (`<prefix>-card`, `<prefix>-key-input`, …). */
  testIdPrefix?: string
}

function PowerUpFooter({ onDismiss, testIdPrefix }: { onDismiss?: () => void; testIdPrefix: string }) {
  return (
    <div className="flex items-center justify-between pt-1">
      <Link href={SETTINGS_HREF} data-testid={`${testIdPrefix}-settings-link`}
        className="text-xs text-muted-foreground hover:text-foreground hover:underline">
        {PREFER_SETTINGS}
      </Link>
      {onDismiss && (
        <button type="button" onClick={onDismiss} className="text-xs text-muted-foreground hover:text-foreground">
          {MAYBE_LATER}
        </button>
      )}
    </div>
  )
}

export function KeyCard({
  provider: given, label, reason = null, needsAddress = false, hasWorkingKey = false, onSaved, dismissible = false,
  testIdPrefix = KEY_CARD_TEST_ID,
}: KeyCardProps) {
  const registry = useProviderRegistry()
  const [picked, setPicked] = useState(RECOMMENDED_PROVIDER)
  const [dismissed, setDismissed] = useState(false)
  const save = useKeyCardSave(onSaved)
  if (dismissed) return null

  const provider = given ?? picked
  const name = given ? label || providerLabel(registry, given) : null
  if (name && hasWorkingKey && !save.outcome) {
    return <KeyCardNotice testIdPrefix={testIdPrefix} provider={provider} kind="works" title={name} line={keyWorks(name)} />
  }
  const passed = save.outcome?.ok === true
  const dismiss = dismissible ? () => setDismissed(true) : undefined
  const buttonLabel = name ?? (provider === RECOMMENDED_PROVIDER ? RECOMMENDED_LABEL : null)
  return (
    <KeyCardFrame testId={`${testIdPrefix}-card`} provider={given} state={passed ? 'saved' : 'form'}>
      <KeyCardHeader title={name ? addKeyFor(name) : KEEP_AUTO_RUNNING} framing={name ? 'provider' : 'power-up'}
        onDismiss={dismiss} testIdPrefix={testIdPrefix} />
      {name ? (
        reason && <p className="text-sm leading-snug text-foreground/80" data-testid={`${testIdPrefix}-reason`}>{reason}</p>
      ) : (
        <p className="text-sm leading-snug text-foreground/80">{CONNECT_YOUR_KEY}</p>
      )}
      {!name && <OpenRouterRecommendation testIdPrefix={testIdPrefix} />}
      {!passed && (
        <KeyCardForm provider={provider} buttonLabel={buttonLabel} needsAddress={needsAddress} busy={save.busy}
          onSave={save.save} testIdPrefix={testIdPrefix} />
      )}
      {save.outcome && <KeyCardResult outcome={save.outcome} passedNote={name ? null : CATALOG_UNLOCKED} testIdPrefix={testIdPrefix} />}
      {!name && !passed && <OtherProviders provider={picked} onPick={setPicked} testIdPrefix={testIdPrefix} />}
      {!name && <PowerUpFooter onDismiss={dismiss} testIdPrefix={testIdPrefix} />}
    </KeyCardFrame>
  )
}
