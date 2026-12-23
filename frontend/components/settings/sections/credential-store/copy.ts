/**
 * PRD-293 US-407 (second half), D17 — the words of Settings → Credentials: the list, a credential opened in
 * place, the add form, Test, Delete and the side column.
 */

/** The query parameter a credential is opened in place under; `new` opens the add form. */
export const OPEN_PARAM = 'open'
export const NEW_VALUE = 'new'

/** What keeps working while the list could not be read. */
export const FAILED_DETAIL = 'This is a failed load, not an empty list. Your credentials are unchanged and still in use.'

// ===== The list =====
export const LIST_TITLE = 'Stored credentials'
export const LIST_LINE = 'Encrypted credentials for services and integrations. Their values are never shown.'
export const SEARCH_LABEL = 'Search credentials'
export const SEARCH_PLACEHOLDER = 'Search by name or description'
export const ENVIRONMENT_LABEL = 'Environment'
export const ALL_ENVIRONMENTS = 'All environments'
export const ENVIRONMENTS: readonly { readonly value: string; readonly label: string }[] = [
  { value: 'development', label: 'Development' },
  { value: 'staging', label: 'Staging' },
  { value: 'production', label: 'Production' },
]
export const NOTHING_STORED = 'No credentials are stored yet.'
export const NOTHING_STORED_HINT = 'Agents and Playbooks that call a service need one. Add the first credential to connect a service.'
export const NO_MATCH = 'No credential matches that search.'
export const NOT_FOUND = 'That credential is not on this workspace.'

export const ADD_A_CREDENTIAL = 'Add a credential'
export const TEST = 'Test'
export const TESTING = 'Testing…'
export const DELETE = 'Delete'

export function storedCount(count: number): string {
  return count === 1 ? '1 credential stored' : `${count} credentials stored`
}

export function setLine(day: string): string {
  return `Set ${day}`
}
export function expiresLine(day: string): string {
  return `Expires ${day}`
}
export const EXPIRED_WORD = 'Expired'

export const TEST_WORDS: Readonly<Record<string, string>> = {
  passed: 'Test passed',
  failed: 'Test failed',
  pending: 'Test pending',
  not_tested: 'Not tested',
}

// ===== A credential opened in place =====
export const BACK_TO_LIST = 'Credentials'
export const OPEN_LINE = 'Change its details here. A secret value is never shown: set a new one on its own.'
export const DETAILS_TITLE = 'Details'
export const DETAILS_LINE = 'Saved with the section’s Save.'
export const SECRETS_TITLE = 'Secrets'
export const SECRETS_LINE = 'Each secret is saved on its own. The saved value stays in use until a new one is saved.'
export const NO_SECRETS = 'This type of credential holds no secret value.'
export const NAME_LABEL = 'Name'
export const DESCRIPTION_LABEL = 'Description'
export const TAGS_LABEL = 'Tags'
export const TAGS_HELP = 'Separate tags with commas.'
export const ENVIRONMENT_HELP = 'Fixed when the credential is added.'
export const TYPE_LABEL = 'Type'
export const NAME_REQUIRED = 'Enter a name for the credential.'
export const DETAIL_FAILED = 'The saved fields of this credential could not be read, so nothing here can be changed. Nothing was changed.'
export const RETRY = 'Retry'
export const EMPTY_SECRET = 'Enter a value first. An empty value is never saved.'

// ===== Side column =====
export const FACTS_TITLE = 'Facts'
export const LAST_TEST_TITLE = 'Last test'
export const NO_TEST_YET = 'This credential has not been tested.'
export const USED_BY_TITLE = 'Used by'
export const USED_BY_UNKNOWN = 'Where this credential is used is not shown here yet.'
export const AUDIT_TITLE = 'Audit log'

export function testedLine(word: string, day: string | null): string {
  return day ? `${word}, ${day}.` : `${word}.`
}

// ===== Delete =====
export const DELETE_TITLE = 'Delete this credential'
export const DELETE_LINE = 'Removes the stored values for good. You are asked first.'

export function deleteTitle(name: string): string {
  return `Delete ${name}?`
}
export const DELETE_INTRO = 'This is what changes:'
export const DELETE_CHANGES: readonly string[] = [
  'The encrypted values are removed and cannot be recovered.',
  'Whatever uses this credential can no longer reach the service.',
]
export const DELETE_NOTE = 'This takes effect at once.'
export const DELETE_TICK = 'I understand that this credential is deleted for good.'
export const DELETE_CONFIRM = 'Delete credential'

export function usedByChange(names: readonly string[]): string {
  return `It is used by ${names.join(', ')}, which will stop working.`
}

// ===== Add =====
export const ADD_TITLE = 'Add a credential'
export const ADD_LINE = 'Only credential types used by Automatos features are offered here. Existing saved credentials of any type can still be opened and edited.'
export const TYPE_PLACEHOLDER = 'Choose a type'
export const TYPE_FILTER_PLACEHOLDER = 'Filter types (e.g. postgres, telemetry, ssh)…'
export const MODEL_KEYS_HINT = 'AI model keys (OpenAI, Anthropic, Gemini, Bedrock) are managed in'
export const MODEL_KEYS_LINK_LABEL = 'Settings → Models'
export const TOOLS_LINK_LABEL = 'Tools & Integrations'
export const CHANNELS_LINK_LABEL = 'Settings → Channels'
export const TYPES_FAILED = 'The credential types could not be read. Try again in a moment.'
export const NO_TYPES = 'This install offers no credential type.'
export const CREATE = 'Create credential'
export const CREATING = 'Creating…'
export const TYPE_REQUIRED = 'Choose a type of credential.'

export function missingFields(names: readonly string[]): string {
  return `Fill in the required fields: ${names.join(', ')}.`
}
export const NOT_CREATED_FALLBACK = 'Not created. Try again in a moment.'

// ===== A connection made through the integration platform (create and secret save) =====
export const FINISH_TITLE = 'Finish connecting'
export const FINISH_LINE = 'An install window should have opened. Click “Install app” there to finish. If you do not see it, open the install address yourself.'
export const INSTALL_URL_LABEL = 'Install address'
export const COPY_URL = 'Copy'
export const OPEN_URL = 'Open'
export const DONE = 'Done'
export const UNSUPPORTED_FALLBACK = 'This type is not supported by the integration platform. It was saved, but no live connection was made.'
export const BRIDGE_ERROR_PREFIX = 'Saved, but the platform connection failed: '
export const BRIDGE_ERROR_UNKNOWN = 'unknown error.'
