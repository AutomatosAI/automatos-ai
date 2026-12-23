import { expect, type Page } from '@playwright/test'
import { answerAuto } from './auto'
import { answerGovernance, LIVE_APPROVALS } from './governance'
import { answerModels, PROVIDER_WITH_A_KEY } from './models'
import type { SamplePage } from './open-page'
import { answerLooks, answerThemes, INSTALLED_THEMES_LINE, SAVED_LOOK_COUNT } from './themes'
import { answerTools, YOUR_APPS_SHOWN } from './tools'

// PRD-315 section 6: the pages the length spec opens, how long each may be, the sample data each is given,
// and what must be drawn before it is measured, so that a page that is empty or failed to load never passes.
//
// Settings > Billing has a limit in the PRD and is not here: the local edition cannot draw it. Its reads run
// only in the hosted build (`enabled: isSaaS`, fixed when the frontend is built). An answer to
// GET /api/settings/edition that says billing is on would list the section, which would then never get its
// plans or its ledger.

export interface LongPage extends SamplePage {
  /** At most this many screens at 1440 x 900, as the page opens. */
  readonly limit: number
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
    // The card starts closed, so its line says what is in it.
    await expect(page.getByTestId('themes-installed')).toContainText(INSTALLED_THEMES_LINE)
  },
}

/** 30 apps connected, and something in each developer block. */
const TOOLS_PAGE: LongPage = {
  name: 'tools', title: 'Tools', path: '/tools', limit: 3.0,
  giveData: answerTools,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('your-apps').getByTestId('connected-app-card')).toHaveCount(YOUR_APPS_SHOWN)
    await expect(page.getByTestId('all-apps').getByTestId('catalogue-app-card').first()).toBeAttached()
    await expect(page.getByTestId('developer-blocks')).toBeAttached()
  },
}

/** Waves 1 and 2 of the PRD. Each later wave adds its pages here. */
export const LONG_PAGES: readonly LongPage[] = [
  MODELS_PAGE, GOVERNANCE_PAGE, LOOK_PAGE, WORKSPACE_LOOK_PAGE, ICONS_PAGE, THEMES_PAGE, AUTO_PAGE, TOOLS_PAGE,
]
