/**
 * PRD-293 US-403 — the words of the theme part of Settings → You → Appearance: a person's own choice among the
 * installed themes. The badges' words stay in `components/settings/themes/theme-labels.ts`; the opt-in wording is the
 * server's.
 */
import { themeName } from '@/components/settings/themes/theme-labels'
import type { InstalledTheme } from '@/lib/api-client'
import { CORE_STYLE_CHOICES } from '@/lib/theme-host/choice-sync'

/** The part, where it says that it is loading or did not load. */
export const PART_NAME = 'Theme'

export const CHOICE_TITLE = 'Your theme'
export const CHOICE_LINE =
  'Choose how Automatos looks for you in this workspace. A private theme runs code nobody at Automatos reviewed, so you opt in to it before it runs for you.'

/** Members may not choose (services/themes/choices.py refuses the choice): the reason, and who decides. */
export const CHOICE_LOCKED = 'An owner or admin of this workspace chose its theme for everyone: the workspace default applies.'

/** The name of a choice as the server holds it: a built-in style or an installed theme; null when it is neither. */
function choiceName(choice: string | null, installs: readonly InstalledTheme[]): string | null {
  const install = installs.find((each) => each.installId === choice)
  return install ? themeName(install) : CORE_STYLE_CHOICES.find((each) => each.style === choice)?.name ?? null
}

/** The closed card's line: "Studio in use, 3 themes to choose from". */
export function choiceSummary(installs: readonly InstalledTheme[], choice: string | null, membersMayChoose: boolean): string {
  const name = choiceName(choice, installs)
  const inUse = name === null ? [] : [`${name} in use`]
  if (!membersMayChoose) return [...inUse, 'set by your workspace'].join(', ')
  const count = installs.length
  const installed = count === 0 ? 'no themes added' : `${count} ${count === 1 ? 'theme' : 'themes'} to choose from`
  return [...inUse, installed].join(', ')
}

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'Automatos keeps the theme you use now.'
