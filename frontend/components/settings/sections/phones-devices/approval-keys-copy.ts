/**
 * PRD-316 §4.2 — the words of the approval keys card, and the lines an approver's key adds to an Executor's configuration.
 */
import type { ApproverKey } from '@/lib/api/changes'

export const KEYS_TITLE = 'Approval keys'
export const KEYS_LINE = 'A passkey you approve changes to your systems with. It is separate from how you sign in, and its private half never leaves your device.'
export const NO_KEYS = 'You have no approval key yet.'
export const KEYS_FAILED = 'Could not load your approval keys.'
export const KEYS_RETRY = 'Try again'

export const ADD_KEY = 'Add an approval key'
export const NAME_LABEL = 'Name'
export const NAME_HINT = 'So you can tell your keys apart, such as “Work laptop”.'
export const NAME_NEEDED = 'Give the key a name.'
export const NAME_MAX = 80
export const MAKE_LINE = 'Your device makes the passkey, then you use it once to show that it works.'
export const MAKE_IT = 'Make the passkey'
export const CONFIRM_LINE = 'The passkey is made. Use it once now to add it.'
export const CONFIRM_IT = 'Use it and add it'
export const ADDED_TITLE = 'One more step: tell the Executor'
export const ADDED_LINE = 'The Executor accepts only the keys in its own configuration, which Automatos cannot change. Give these lines to whoever looks after it, and read them the key’s id by phone or in person. They are shown only now.'
export const LINES_LABEL = 'Copy the lines'
export const DONE = 'Done'
export const ADD_FAILED = 'The key was not added. Try again.'
export const ANOTHER_KEY = 'Automatos answered with a different key from the one your device made. Do not use it, and tell whoever looks after this install.'

export const NO_PERSON = 'Automatos did not say who this key is for, so it was not added. Tell whoever looks after this install.'

export const REMOVE_KEY = 'Remove'
export const REMOVE_EFFECT = 'It stops working in Automatos at once. Take its lines out of the Executor’s configuration too. The passkey stays on your device until you delete it there.'
export const REMOVE_FAILED = 'The key was not removed. Try again.'
export const removeLabel = (name: string): string => `Remove ${name}`
export const removeTitle = (name: string): string => `Remove ${name}?`

export const LINES_LOST = 'Its lines were shown once, when it was added. If they were lost, remove this key and add a new one.'
export const keyIdWords = (key: Pick<ApproverKey, 'keyid'>): string => `Key id ${key.keyid}`

/** A key as the Executor is told to trust it, and the address it signs at. */
export type KeyToTrust = Pick<ApproverKey, 'keyid' | 'subject' | 'public_key'> & { readonly site: string }

const dayOf = (at: string): string => new Date(at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })

/** "Added 22 Dec 2026 · Never used · Stays on one device". */
export function keyFacts(key: ApproverKey): string {
  return [
    key.created_at && `Added ${dayOf(key.created_at)}`,
    key.last_used_at ? `Last used ${dayOf(key.last_used_at)}` : 'Never used',
    key.synced ? 'Copied between your devices by your password manager' : 'Stays on one device',
  ].filter(Boolean).join(' · ')
}

/** Which connected Executors know this key, and which do not. */
export function knownWords(key: ApproverKey, executors: readonly string[]): string {
  const missing = executors.filter((id) => !key.known_to.includes(id))
  if (executors.length === 0) return 'No Executor is connected.'
  if (missing.length === 0) return `Known to ${executors.join(', ')}.`
  return `Not in the configuration of ${missing.join(', ')} yet, so it cannot approve anything there. ${LINES_LOST}`
}

/** What the customer adds to the Executor's configuration. They decide what the key may approve: it starts at the least. */
export function configLines(key: KeyToTrust): string {
  return [
    `# Under [automatos], if it is not there yet: site = "${key.site}"`,
    '[[approvers]]',
    `keyid = "${key.keyid}"`,
    `subject = "${key.subject}"`,
    'type = "passkey"',
    `public_key = "${key.public_key}"`,
    'max_risk = "low"  # or "medium", or "high"',
    'templates = ["*"]  # or the names of the templates it may approve',
  ].join('\n')
}
