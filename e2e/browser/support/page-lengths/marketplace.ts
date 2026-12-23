import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { many } from './sample'

// PRD-315 fix 4.6: six listed themes for the Marketplace, which opens on its Themes tab. The rest of the page is
// the real backend's.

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
