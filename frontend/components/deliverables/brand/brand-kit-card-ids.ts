/**
 * PRD-315 6.7 — the Brand kit page's cards: their names, and which of them hold a change not saved yet. The first
 * seven are one kit with one Save; the other three keep their own changes.
 */
import type { BrandKit } from '@/components/documents/blocks/types'
import { kitToSave } from './use-brand-kit-form'

export const KIT_CARD_IDS = ['identity', 'colours', 'fonts', 'company', 'voice', 'spacing', 'locale'] as const
export type KitCardId = (typeof KIT_CARD_IDS)[number]

export const BRAND_CARD_IDS = [...KIT_CARD_IDS, 'references', 'examples', 'tools'] as const
/** The name the open cards are kept under in this browser. */
export const BRAND_CARDS_KEPT_AS = 'deliverables.brand-kit'

export const KIT_CARD_TITLES: Readonly<Record<KitCardId, string>> = {
  identity: 'Name and logo',
  colours: 'Colours',
  fonts: 'Fonts',
  company: 'Company contact',
  voice: 'Voice and handles',
  spacing: 'Spacing and logo size',
  locale: 'Country, currency and dates',
}

/** The fields each card edits. An uploaded file is stored as it is uploaded, so none is listed. */
const CARD_FIELDS: Readonly<Record<KitCardId, ReadonlyArray<keyof BrandKit>>> = {
  identity: ['name', 'tagline', 'logo_url', 'logo_mark_url'],
  colours: ['primary_color', 'secondary_color', 'text_color', 'palette', 'accent_use'],
  fonts: ['font_family', 'heading_font', 'type_scale'],
  company: ['company'],
  voice: ['voice', 'social_handles'],
  spacing: ['spacing_unit_pt', 'page_margin_mm', 'logo_rules'],
  locale: ['country', 'currency', 'date_style'],
}

/** The cards whose fields differ from the kit as the server last held it, in the page's order. */
export function unsavedKitCards(kit: BrandKit, stored: BrandKit | null): KitCardId[] {
  if (stored === null) return []
  const [now, before] = [kitToSave(kit), kitToSave(stored)]
  return KIT_CARD_IDS.filter((id) => CARD_FIELDS[id].some((field) => JSON.stringify(now[field]) !== JSON.stringify(before[field])))
}
