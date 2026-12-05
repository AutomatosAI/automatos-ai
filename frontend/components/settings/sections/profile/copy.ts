/**
 * PRD-293 US-403 — the words of Settings → Profile, in one place. The local email's note is the server's
 * (`email_note` in GET /api/profile); the enterprise sentence is the edition's own (`PROFILE_MANAGED_NOTE`).
 */

/** After "Nothing was changed." on the failed card: what keeps working meanwhile. */
export const FAILED_DETAIL = 'Auto keeps the name it greets you by.'

// The local edition's form
export const PROFILE_CARD_TITLE = 'Your profile'
export const PROFILE_CARD_LINE =
  'Who Auto is talking to on this install. There is no login here: this is a profile, not an account.'
/** The form's name on the Save bar and in its refusal: "Your profile was not saved: …". */
export const PROFILE_PART_LABEL = 'Your profile'

export const NAME_LABEL = 'Display name'
export const NAME_HELP = 'Auto greets you by this name. Leave it blank and Auto stays generic.'
export const NAME_PLACEHOLDER = 'The name Auto greets you by'
export const USERNAME_LABEL = 'Username'
export const USERNAME_PLACEHOLDER = 'letters, digits, . _ -'
export const AVATAR_LABEL = 'Avatar URL'
export const AVATAR_HELP = 'The address of your picture. Leave it blank for your initials.'
export const AVATAR_PLACEHOLDER = 'https://…'
export const EMAIL_LABEL = 'Email'
export const AVATAR_INITIALS = 'Avatar initials'
/** The name shown when the local operator has set none and has no email. */
export const OPERATOR_FALLBACK = 'Operator'

/** The field lengths `PUT /api/profile` accepts (orchestrator/api/profile.py `ProfileUpdate`). */
export const NAME_MAX_LENGTH = 255
export const USERNAME_MAX_LENGTH = 255
export const AVATAR_MAX_LENGTH = 500

// The hosted edition's account panel
/** Shown in place of the account panel when nobody is signed in. */
export const SIGNED_OUT_LINE = 'Sign in to see your account.'

// The enterprise edition
export const ACCOUNT_CARD_TITLE = 'Your account'
export const ENTERPRISE_NAME_LABEL = 'Name'
export const WORKSPACE_CARD_TITLE = 'Workspace'
export const WORKSPACE_NAME_LABEL = 'Workspace'
export const WORKSPACE_ROLE_LABEL = 'Your role'
/** Each locked row: who changes it. The card's line says it in full. */
export const MANAGED_BY_ORGANISATION = "Changed in your organisation's sign-in."

// The side column
export const WORKSPACE_ID_TITLE = 'Workspace ID'
export const WORKSPACE_ID_LINE = 'Include this ID when reporting an issue: it identifies your workspace in the logs.'
export const WORKSPACE_ID_LOADING = 'Loading…'
export const NO_WORKSPACE = 'No workspace'
export const COPY = 'Copy'
export const COPIED = 'Copied'
export const COPY_WORKSPACE_ID = 'Copy the workspace ID'

export const INSTALL_TITLE = 'This install'

/** "Local edition · version 0.12.0", or the edition alone until the API has reported its version. */
export function installLine(edition: string, version: string | null): string {
  return version ? `${edition} · version ${version}` : edition
}
