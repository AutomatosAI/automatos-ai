import type { Page } from '@playwright/test'
import { answerRead, changeRead, objectAt, objectsAt, type JsonObject } from './answers'
import { hoursFromNow } from './sample'

// PRD-315 section 6: a workspace with three installed themes, and a person with four looks of their own,
// for the two Appearance pages of Settings. The presets, the fonts and the theme settings are the
// real backend's.

interface ThemeSample {
  readonly slug: string
  readonly name: string
  readonly version: string
  readonly pinned: string | null
  readonly pending: string | null
}

const THEMES: readonly ThemeSample[] = [
  { slug: 'harbour', name: 'Harbour', version: '1.4.0', pinned: null, pending: '1.5.0' },
  { slug: 'meadow', name: 'Meadow', version: '2.0.1', pinned: '2.0.1', pending: null },
  { slug: 'slate', name: 'Slate', version: '0.9.3', pinned: null, pending: null },
]
/** What the closed Installed themes card says of them (`installedSummary`, settings/sections/themes/copy.ts). */
export const INSTALLED_THEMES_LINE = `${THEMES.length} themes, 1 update`
/** What the closed Your theme card says of them (`choiceSummary`, settings/sections/theme/copy.ts). */
export const THEMES_TO_CHOOSE_LINE = `${THEMES.length} themes to choose from`

function sampleUuid(kind: string, index: number): string {
  return `00000000-0000-4000-8000-0000000${kind}${String(index + 1).padStart(3, '0')}`
}

/** `install_row` (orchestrator/services/themes/updates.py). */
function installRow(theme: ThemeSample, index: number): JsonObject {
  const packageId = sampleUuid('ba', index)
  return {
    installId: sampleUuid('a1', index), themeId: `sample/${theme.slug}`, name: theme.name, packageId,
    version: theme.version, ownerType: 'marketplace', reviewed: true, private: false, isDefault: false,
    pinnedVersion: theme.pinned, previousPackageId: null,
    pendingPackageId: theme.pending === null ? null : sampleUuid('be', index), pendingVersion: theme.pending,
    installedAt: hoursFromNow(-24 * 30), optIn: { required: false, wording: '', packageId }, revoked: null,
    needsUpdate: false, signature: { state: 'verified', keyId: 'sample-key' },
  }
}

/** One install's pin in `GET /api/themes/settings`. */
function pinRow(theme: ThemeSample, index: number): JsonObject {
  return {
    installId: sampleUuid('a1', index), themeId: `sample/${theme.slug}`, version: theme.version,
    pinnedVersion: theme.pinned,
    pinnableVersions: theme.pending === null ? [theme.version] : [theme.version, theme.pending],
  }
}

export async function answerThemes(page: Page): Promise<void> {
  await answerRead(page, '/api/themes/installed', { installs: THEMES.map(installRow) })
  await changeRead(page, '/api/themes/settings', (answer) => ({ ...answer, pins: THEMES.map(pinRow) }))
}

const SAVED_LOOK_NAMES = ['Quiet mornings', 'Print room', 'Large type', 'Late shift'] as const
export const SAVED_LOOK_COUNT = SAVED_LOOK_NAMES.length

/** Four saved looks, each made from one of the backend's presets with Studio's own colours. */
function withSavedLooks(answer: JsonObject): JsonObject {
  const presets = objectsAt(answer, 'presets')
  if (presets.length === 0) return answer
  const saved = SAVED_LOOK_NAMES.map((name, index) => ({
    id: `sample-look-${index + 1}`,
    name,
    look: { ...objectAt(presets[index % presets.length], 'look'), colours: null },
  }))
  return { ...answer, mine: { ...objectAt(answer, 'mine'), saved } }
}

export async function answerLooks(page: Page): Promise<void> {
  await changeRead(page, '/api/themes/studio-look', withSavedLooks)
}
