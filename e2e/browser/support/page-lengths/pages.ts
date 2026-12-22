import { expect, type Page } from '@playwright/test'
import { answerRead } from './answers'
import { answerAuto } from './auto'
import { answerGovernance, LIVE_APPROVALS } from './governance'
import { answerModels, PROVIDER_WITH_A_KEY } from './models'
import { AGENTS_ANSWER } from './sample'
import { answerLooks, answerThemes, FIRST_THEME_NAME, SAVED_LOOK_COUNT } from './themes'

// PRD-315 section 6: the pages the length spec opens, how long each may be, the sample data each is given,
// and what must be drawn before it is measured, so that a page that is empty or failed to load never passes.
//
// Settings > Billing has a limit in the PRD and is not here: the local edition cannot draw it. Its reads run
// only in the hosted build (`enabled: isSaaS`, fixed when the frontend is built). An answer to
// GET /api/settings/edition that says billing is on would list the section, which would then never get its
// plans or its ledger.

export interface LongPage {
  /** The name of its pictures. */
  readonly name: string
  /** What a report calls it. */
  readonly title: string
  readonly path: string
  /** At most this many screens at 1440 x 900, as the page opens. */
  readonly limit: number
  readonly giveData: (page: Page) => Promise<void>
  /** Waits for the page's own cards, with the sample data in them. */
  readonly expectDrawn: (page: Page) => Promise<void>
}

/** The anchor of a provider's card on Models (`providerBlockAnchor`, lib/settings/models-links.ts). */
export function providerAnchor(provider: string): string {
  return `model-provider-${provider}`
}

const PROVIDERS_OPEN = 'from 4 providers'

export const MODELS_PAGE: LongPage = {
  name: 'settings-models', title: 'Settings, Models', path: '/settings/models', limit: 2.0,
  giveData: answerModels,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('default-model')).toBeVisible()
    await expect(page.locator(`#${providerAnchor(PROVIDER_WITH_A_KEY)}`)).toBeVisible()
    await expect(page.getByTestId('models-usable')).toContainText(PROVIDERS_OPEN)
  },
}

export const GOVERNANCE_PAGE: LongPage = {
  name: 'governance', title: 'Governance', path: '/command-center/governance', limit: 2.0,
  giveData: answerGovernance,
  expectDrawn: async (page) => {
    await expect(page.getByRole('button', { name: 'Grant', exact: true })).toHaveCount(LIVE_APPROVALS)
  },
}

export const AUTO_PAGE: LongPage = {
  name: 'settings-auto', title: 'Settings, Auto', path: '/settings/auto', limit: 1.5,
  giveData: answerAuto,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('auto-card-model')).toBeVisible()
    await expect(page.getByTestId('what-auto-depends-on')).toContainText('All ready')
  },
}

const LOOK_PAGE: LongPage = {
  name: 'settings-look', title: 'Settings, Look', path: '/settings/look', limit: 1.5,
  giveData: answerLooks,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('look-group-colours')).toBeVisible()
    await expect(page.getByTestId('saved-look')).toHaveCount(SAVED_LOOK_COUNT)
  },
}

const WORKSPACE_LOOK_PAGE: LongPage = {
  name: 'settings-workspace-look', title: 'Settings, Workspace look', path: '/settings/workspace-look', limit: 1.5,
  giveData: answerLooks,
  expectDrawn: (page) => expect(page.getByTestId('look-group-colours')).toBeVisible(),
}

const ICONS_PAGE: LongPage = {
  name: 'settings-icons', title: 'Settings, Icons', path: '/settings/icons', limit: 1.5,
  giveData: async () => {},
  expectDrawn: async (page) => {
    await expect(page.getByTestId('icon-style-card')).toBeVisible()
    await expect(page.getByTestId('icon-group-sidebar')).toBeVisible()
  },
}

const THEMES_PAGE: LongPage = {
  name: 'settings-themes', title: 'Settings, Themes', path: '/settings/themes', limit: 1.5,
  giveData: answerThemes,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('themes-installed')).toBeVisible()
    await expect(page.getByTestId('themes-installed').getByText(FIRST_THEME_NAME, { exact: true }).first()).toBeAttached()
  },
}

/** Wave 1 of the PRD. Each later wave adds its pages here. */
export const LONG_PAGES: readonly LongPage[] = [
  MODELS_PAGE, GOVERNANCE_PAGE, LOOK_PAGE, WORKSPACE_LOOK_PAGE, ICONS_PAGE, THEMES_PAGE, AUTO_PAGE,
]

/** The sample data every page gets: the agents, which the menu and the pickers read. */
export async function answerShell(page: Page): Promise<void> {
  await answerRead(page, '/api/agents', AGENTS_ANSWER)
}
