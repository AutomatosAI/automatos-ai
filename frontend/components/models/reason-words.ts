/**
 * PRD-315 1.6 — why a provider or a model cannot be used, in words that fit where it is said.
 *
 * The server's sentence for a provider with no key ends "Add one in Settings". That is the way out in the popup, on
 * an agent's page and in the chat, so there it is shown as sent. Inside Settings it would send the person to the page
 * they are on, so there the state alone is said. Where the install keeps keys to itself, the server's sentence says
 * who sets them instead, and it stays everywhere.
 */
import type { ModelReason } from './model-types'
import type { PickMode } from './pick-mode'
import type { KeyPermission } from './use-key-permission'

export const NO_KEY_YET = 'No key yet'
/** A provider the install may hold no key for: only the workspace's own key can run it. */
export const NO_OWN_KEY_YET = `${NO_KEY_YET}. This provider runs on your own key only.`

/** The reasons whose sentence sends the person to Settings, by the server's code. */
const IN_SETTINGS: Readonly<Record<string, string>> = { no_key: NO_KEY_YET, own_key_only: NO_OWN_KEY_YET }

/** The reason as Settings says it. */
export function reasonInSettings(reason: ModelReason, keysKeptToInstall: boolean): string {
  return keysKeptToInstall ? reason.message : IN_SETTINGS[reason.code] ?? reason.message
}

/** The reason as the model list says it: the list to read (`READ_ONLY`) is drawn only inside Settings. */
export function reasonWords(reason: ModelReason, mode: PickMode, permission: KeyPermission): string {
  return mode.kind === 'read' ? reasonInSettings(reason, permission === 'install') : reason.message
}
