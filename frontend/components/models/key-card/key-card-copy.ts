/**
 * PRD-287 §4.8 (D12, US-502) — the words of the key card: onboarding's power-up, the trial-ended banner and the
 * card Auto draws in chat. Where the server sends a sentence (the provider's own words on a refused key, the
 * save's follow-up), the card shows the server's sentence; this file holds the rest.
 */
import { SETTINGS_MODELS_PATH } from '@/lib/settings/models-links'

// Onboarding's framing, where the person picks the provider
export const KEEP_AUTO_RUNNING = 'Keep Auto running on your business'
export const CONNECT_YOUR_KEY = 'Connect your AI key (2 min) and Auto keeps working for you — no interruption.'
export const RECOMMENDED_OPENROUTER = 'Recommended: OpenRouter — one key, every model'
export const HOW_TO_GET_OPENROUTER_KEY = 'How to get an OpenRouter key'
export const OPENROUTER_KEYS_URL = 'https://openrouter.ai/keys'
export const OTHER_PROVIDERS = 'I already use another provider (OpenAI, Anthropic, Google, NVIDIA…)'
// PRD-293 §4.3: a model key is added on Settings → Models, at that section's own address.
export const PREFER_SETTINGS = 'Prefer Settings → Models?'
export const SETTINGS_HREF = SETTINGS_MODELS_PATH
export const MAYBE_LATER = 'Maybe later'
export const CATALOG_UNLOCKED = 'Your full model catalog is unlocked.'
export const RECOMMENDED_PROVIDER = 'openrouter'
export const RECOMMENDED_LABEL = 'OpenRouter'

// The save
export const VALIDATING = 'Validating…'
export const KEY_VALIDATED = 'Key validated.'
export const KEY_DID_NOT_VALIDATE = 'That key did not validate. Check it and try again.'
export const COULD_NOT_REACH = 'Could not reach the server. Try again.'
/** The address a provider's key is saved with, when the registry has no hint of its own (Azure, your own server). */
export const ADDRESS_HINT = 'https://…'

/** The button: the provider's name where the card knows it, else "key". */
export function connectLabel(label: string | null): string {
  return `Connect ${label ?? 'key'}`
}

// The card in chat
export const CHECKING_WHO_ADDS_KEYS = 'Checking who can add keys…'

export function askForKeyFor(label: string): string {
  return `Ask an owner or admin to add a key for ${label}.`
}

export function installSetsKeys(label: string): string {
  return `This install's administrator sets the keys, so a key for ${label} cannot be added here.`
}

export function keyWorks(label: string): string {
  return `${label} has a key that works.`
}
