/**
 * PRD-315 1.1, 1.2, D1 — the cards of Settings → Models that open and close, and the names they are kept under in
 * this browser (`useCardState`). "Agents that cannot run" and Default model are not here: they stay open.
 *
 * Two of them hold cards of their own: Add a provider (the providers this workspace does not use yet) and the
 * install's group. Open all and Close all act on every card, the ones inside another card included.
 */
import { providersForByok } from '@/hooks/use-provider-registry'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'

/** Which page's cards these are, in this browser's storage. */
export const MODELS_CARDS = 'settings.models'

export const ADD_PROVIDER_CARD = 'add-provider'
export const LIMIT_CARD = 'limit'
export const ALL_MODELS_CARD = 'all-models'
export const INSTALL_GROUP = 'install'
/** The cards inside the install's group. */
export const INSTALL_PARTS = {
  orchestrator_llm: 'install:orchestrator_llm',
  system_llm: 'install:system_llm',
  embeddings: 'install:embeddings',
  reranking: 'install:reranking',
  keys: 'install:keys',
  lists: 'install:lists',
  azure: 'install:azure',
} as const

export function providerCardId(provider: string): string {
  return `provider:${provider}`
}

/** Every card that opens and closes for this person. */
export function modelsCardIds(registry: ProviderRegistry, runsTheInstall: boolean): readonly string[] {
  return [
    ...providersForByok(registry).map((spec) => providerCardId(spec.slug)),
    ADD_PROVIDER_CARD, LIMIT_CARD, ALL_MODELS_CARD,
    ...(runsTheInstall ? [INSTALL_GROUP, ...Object.values(INSTALL_PARTS)] : []),
  ]
}
