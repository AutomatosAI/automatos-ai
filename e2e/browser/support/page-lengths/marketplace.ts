import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { hoursFromNow, many, SAMPLE_AGENTS } from './sample'

// PRD-315 fix 4.6: six listed themes for the Marketplace, which opens on its Themes tab, and fix 6.2: a hundred
// listed agents for its Agents tab. The rest of the page is the real backend's.

const THEME_NAMES = ['Harbour', 'Meadow', 'Slate', 'Copper', 'Willow', 'Lantern'] as const

/** `ThemeListing` (frontend/lib/api-client.ts). No cover: a picture of a theme is not what is checked. */
function listing(index: number): JsonObject {
  const name = THEME_NAMES[index]
  const slug = name.toLowerCase()
  return {
    listingId: `sample.${slug}`, themeId: `sample/${slug}`, name, description: 'A calm look with room to read.',
    publisher: { name: 'Sample studio', official: false }, version: '1.0.0', packageId: `sample-package-${index + 1}`,
    signature: { state: 'verified', keyId: 'sample-key' }, compatible: true, uses: [], pricing: 'free', cover: null,
    source: null, revoked: null, installed: null, phoneCover: null,
  }
}

export async function answerMarketplace(page: Page): Promise<void> {
  await answerRead(page, '/api/marketplace/themes', { listings: many(THEME_NAMES.length, listing) })
}

/** The agents listed, and how many the tab draws before Show more (AGENTS_SHOWN_STEP, use-marketplace-agents.ts). */
const LISTED_AGENTS = 100
const AGENTS_SHOWN = 24
export const AGENTS_SHOWN_LINE = `Showing ${AGENTS_SHOWN} of ${LISTED_AGENTS}`
const CATEGORIES = ['sales', 'research', 'writing', 'support'] as const
const TOOL_NAMES = ['Mail', 'Calendar', 'Sheets'] as const
/** One agent in this many comes with tools, which make its card a line taller. */
const WITH_TOOLS_EVERY = 3

/** `MarketplaceItemOut` (orchestrator/api/marketplace.py), an agent's. */
function listedAgent(index: number): JsonObject {
  return {
    id: index + 1, type: 'agent', name: `${SAMPLE_AGENTS[index % SAMPLE_AGENTS.length].name} ${index + 1}`,
    description: 'Reads the sources you picked, writes a short summary of what changed since last week and leaves it for review.',
    creator_name: 'Sample studio', icon: null, category: CATEGORIES[index % CATEGORIES.length], tags: [],
    install_count: LISTED_AGENTS - index, is_featured: false, is_approved: true, version: '1.0.0',
    metadata: { model_id: 'sample/model-large', tool_names: index % WITH_TOOLS_EVERY === 0 ? TOOL_NAMES : [] },
    created_at: hoursFromNow(-24 * (index + 1)), updated_at: hoursFromNow(-index),
  }
}

/** One page of the listed agents, as the address asks for it. */
function agentsPage(url: URL): readonly JsonObject[] {
  const offset = Number(url.searchParams.get('offset') ?? 0)
  const limit = Number(url.searchParams.get('limit') ?? LISTED_AGENTS)
  return many(LISTED_AGENTS, listedAgent).slice(offset, offset + limit)
}

export async function answerMarketplaceAgents(page: Page): Promise<void> {
  await answerRead(page, '/api/marketplace/items', agentsPage)
  await answerRead(page, '/api/marketplace/items/count', { total: LISTED_AGENTS, installs: 5050 })
}
