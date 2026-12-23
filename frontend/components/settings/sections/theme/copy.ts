/**
 * PRD-293 US-403 — the words of Settings → Theme (You): a person's own choice among the installed themes. The
 * badges' words stay in `components/settings/themes/theme-labels.ts`; the opt-in wording is the server's.
 */

export const CHOICE_TITLE = 'Your theme'
export const CHOICE_LINE =
  'Choose how Automatos looks for you in this workspace. A private theme runs code nobody at Automatos reviewed, so you opt in to it before it runs for you.'

/** Members may not choose (services/themes/choices.py refuses the choice): the reason, and who decides. */
export const CHOICE_LOCKED = 'An owner or admin of this workspace chose its theme for everyone: the workspace default applies.'

export const INSTALLING_TITLE = 'Installing themes'
export const MANAGE_LINK = 'Install and update themes under Themes'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'Automatos keeps the theme you use now.'
