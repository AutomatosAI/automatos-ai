import { expect, type Page } from '@playwright/test'
import { answerAuto } from './auto'
import { answerBrandBoard } from './brand-kit'
import { answerCapabilities, CAPABILITIES_PATH, PLUGINS_ON_LINE, SKILLS_ON_LINE } from './capabilities'
import { answerCosts } from './costs'
import { answerGovernance, DECIDED_APPROVALS, LIVE_APPROVALS } from './governance'
import { AGENTS_SHOWN_LINE, answerMarketplaceAgents } from './marketplace'
import { answerModels, PROVIDER_WITH_A_KEY } from './models'
import type { SamplePage } from './open-page'
import { answerSkills, SKILLS_SHOWN } from './skills'
import { answerLooks, answerThemes, INSTALLED_THEMES_LINE, SAVED_LOOK_COUNT, THEMES_TO_CHOOSE_LINE } from './themes'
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
    await expect(page.getByRole('button', { name: 'Approve', exact: true })).toHaveCount(LIVE_APPROVALS)
    await expect(page.getByTestId('decided-approvals')).toContainText(`Decided, ${DECIDED_APPROVALS}`)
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

/** PRD-315 8.3: a person's own theme and look on one page. */
const APPEARANCE_PAGE: LongPage = {
  name: 'settings-appearance', title: 'Settings, Appearance (You)', path: '/settings/appearance', limit: 1.5,
  giveData: async (page) => {
    await answerThemes(page)
    await answerLooks(page)
  },
  expectDrawn: async (page) => {
    // The cards start closed, so each one's line says what is in it.
    await expect(page.getByTestId('theme-choice')).toContainText(THEMES_TO_CHOOSE_LINE)
    await expect(page.getByTestId('look-group-colours')).toBeVisible()
    await expect(page.getByTestId('saved-look')).toHaveCount(SAVED_LOOK_COUNT)
  },
}

/** PRD-315 8.3: the installed themes and the workspace look on one page. */
const WORKSPACE_APPEARANCE_PAGE: LongPage = {
  name: 'settings-workspace-appearance', title: 'Settings, Appearance (Workspace)', path: '/settings/workspace-appearance',
  limit: 1.5,
  giveData: async (page) => {
    await answerThemes(page)
    await answerLooks(page)
  },
  expectDrawn: async (page) => {
    await expect(page.getByTestId('themes-installed')).toContainText(INSTALLED_THEMES_LINE)
    await expect(page.getByTestId('look-group-colours')).toBeVisible()
  },
}

const ICONS_PAGE: LongPage = {
  name: 'settings-icons', title: 'Settings, Icons', path: '/settings/icons', limit: 1.5,
  giveData: async () => {},
  expectDrawn: async (page) => {
    await expect(page.getByTestId('icon-style-card')).toBeVisible()
    await expect(page.getByTestId('icon-group-sidebar')).toBeVisible()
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

/** PRD-315 6.6: a month of spend. The total and the chart stay open; every other block is a closed card. */
const COSTS_PAGE: LongPage = {
  name: 'analytics-costs', title: 'Analytics, LLM & Costs', path: '/analytics?tab=costs', limit: 3.0,
  giveData: answerCosts,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('cost-trend-chart')).toBeVisible()
    await expect(page.getByTestId('costs-models')).toContainText('24 models')
    await expect(page.getByTestId('costs-openrouter')).toContainText('left now')
  },
}

const MARKETPLACE_AGENTS_PAGE: LongPage = {
  name: 'marketplace-agents', title: 'Marketplace, Agents', path: '/marketplace?tab=agents', limit: 3.0,
  giveData: answerMarketplaceAgents,
  expectDrawn: async (page) => {
    await expect(page.getByText(AGENTS_SHOWN_LINE)).toBeAttached()
  },
}

const SKILLS_PAGE: LongPage = {
  name: 'agents-skills', title: 'Agents, Skills', path: '/agents/skills', limit: 3.0,
  giveData: answerSkills,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('skill-row')).toHaveCount(SKILLS_SHOWN)
  },
}

/** PRD-315 6.4: an agent with 12 of 117 skills on. What is on comes first; the rest is a closed card. */
const CAPABILITIES_PAGE: LongPage = {
  name: 'agent-capabilities', title: 'Agent, Capabilities', path: CAPABILITIES_PATH, limit: 3.0,
  giveData: answerCapabilities,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('capability-count')).toHaveText(PLUGINS_ON_LINE)
    await expect(page.getByTestId('skill-count')).toHaveText(SKILLS_ON_LINE)
  },
}

const BRAND_KIT_PAGE: LongPage = {
  name: 'brand-kit', title: 'Deliverables, Brand kit', path: '/deliverables?tab=brand', limit: 3.0,
  giveData: answerBrandBoard,
  expectDrawn: async (page) => {
    await expect(page.getByTestId('brand-kit-cards')).toBeVisible()
    await expect(page.getByTestId('kit-save-bar')).toBeAttached()
  },
}

/** Every page of the PRD's section 6 that the local edition can draw. */
export const LONG_PAGES: readonly LongPage[] = [
  MODELS_PAGE, GOVERNANCE_PAGE, APPEARANCE_PAGE, WORKSPACE_APPEARANCE_PAGE, ICONS_PAGE, AUTO_PAGE, TOOLS_PAGE, COSTS_PAGE,
  MARKETPLACE_AGENTS_PAGE, SKILLS_PAGE, CAPABILITIES_PAGE, BRAND_KIT_PAGE,
]
