/**
 * The Marketplace's tabs, in order, with their icons, and the tab a `?tab=` link opens: the one
 * Marketplace page (marketplace-homepage.tsx, PRD-270 §5.7) draws its strip from here, for a member
 * and a signed-out visitor alike. Which public read each tab draws is here too, for the visitor's
 * item detail and shared links (public/public-deep-link.tsx) and a link's share card (US-270-10).
 */
import { BookOpen, Bot, Palette, Puzzle, Store } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'

import type { PublicMarketplaceType } from '@/lib/marketplace/public-items'
import { MAX_PARAM_LENGTH } from '@/lib/marketplace/return-after-sign-in'
import { SETTINGS_MODELS_PATH, settingsModelPath } from '@/lib/settings/models-links'
import { TOOLS_PATH, toolsAppPath } from '@/lib/tools/links'

import { THEMES_TAB_LABEL, THEMES_TAB_VALUE } from './themes/listing-format'

export const TAB_ICONS: Record<string, LucideIcon> = {
  packages: Store,
  agents: Bot,
  recipes: BookOpen,
  capabilities: Puzzle,
  [THEMES_TAB_VALUE]: Palette,
}

export const CATEGORY_TABS = [
  // PRD-261: the Themes storefront leads the Marketplace, and the Marketplace opens on it (Gerard,
  // 30 Oct 2026; the tab named "Themes", not "Skins", D3/Q11). Packages follow (PRD-230).
  { value: THEMES_TAB_VALUE, label: THEMES_TAB_LABEL },
  { value: 'packages', label: 'Packages' },
  { value: 'agents', label: 'Agents' },
  { value: 'recipes', label: 'Playbooks' },
  { value: 'capabilities', label: 'Capabilities' },
]

export const CAPABILITIES_TAB_VALUE = 'capabilities'
export const PLUGINS_SUB_TAB = 'plugins'
export const SKILLS_SUB_TAB = 'skills'
/** The Capabilities tab's sub-tabs, in order; a `?tab=` link may name one (PRD-270 K21, K22). */
export const CAPABILITY_SUB_TABS = [PLUGINS_SUB_TAB, SKILLS_SUB_TAB] as const

/** A tab that draws a public read (PRD-270 K10), by its value in a Marketplace link (`?tab=`). */
export interface PublicItemTab {
  readonly tab: string
  readonly type: PublicMarketplaceType
}

/**
 * The tabs of CATEGORY_TABS but Themes and Capabilities, and the public read each draws: a visitor's
 * shared link (public/public-deep-link.tsx) and a link's share card (lib/marketplace/share-card-read.ts).
 */
export const PUBLIC_ITEM_TABS: readonly PublicItemTab[] = [
  { tab: 'packages', type: 'packages' },
  { tab: 'agents', type: 'agents' },
  { tab: 'recipes', type: 'playbooks' },
]
/** The Capabilities sub-tabs, with their labels, and the public read each draws. */
export const PUBLIC_CAPABILITY_TABS: readonly (PublicItemTab & { readonly label: string })[] = [
  { tab: PLUGINS_SUB_TAB, type: 'plugins', label: 'Plugins' },
  { tab: SKILLS_SUB_TAB, type: 'skills', label: 'Skills' },
]

/** The public read a link's tab value draws, or null (Themes reads the catalogue). */
export function publicReadOfTab(tab: string): PublicMarketplaceType | null {
  return [...PUBLIC_ITEM_TABS, ...PUBLIC_CAPABILITY_TABS].find((entry) => entry.tab === tab)?.type ?? null
}

/** The tab a `?tab=` link opens, and the Capabilities sub-tab that tab opens on. */
export interface OpenedMarketplaceTab {
  readonly tab: string
  readonly capability: string
}

/**
 * The tab a `?tab=` link names, by its value or its label (`?tab=playbooks`, as the Playbooks grid
 * links here), else Themes, the tab the Marketplace opens on.
 */
function initialMarketplaceTab(param: string | null | undefined): string {
  const wanted = param?.trim().toLowerCase()
  const named = CATEGORY_TABS.find((tab) => tab.value === wanted || tab.label.toLowerCase() === wanted)
  return named?.value ?? THEMES_TAB_VALUE
}

/**
 * The tab, and the Capabilities sub-tab, a `?tab=` link opens: a Plugins or Skills link
 * (`?tab=plugins`, `?tab=skills`, as the visitor's Add links name them) opens Capabilities on it;
 * any other opens the tab it names on Plugins. The member page and the visitor's read it alike.
 */
export function openedMarketplaceTab(param: string | null | undefined): OpenedMarketplaceTab {
  const wanted = param?.trim().toLowerCase()
  const capability = CAPABILITY_SUB_TABS.find((value) => value === wanted)
  if (capability) return { tab: CAPABILITIES_TAB_VALUE, capability }
  return { tab: initialMarketplaceTab(param), capability: CAPABILITY_SUB_TABS[0] }
}

/**
 * PRD-286 Wave 2 (D1) — the Applications tab left the Marketplace for Tools & Integrations. Its old
 * links, by value or label (`?tab=tools`, `?tab=applications`), are retired tabs.
 */
const RETIRED_APPLICATIONS_TABS: ReadonlySet<string> = new Set(['tools', 'applications'])

/**
 * PRD-287 (D4) — the LLMs tab left the Marketplace for Settings → Models. Its old links
 * (`?tab=llms`, by value or label) are retired tabs too.
 */
const RETIRED_LLMS_TABS: ReadonlySet<string> = new Set(['llms'])

/** The link's item, trimmed, or null when it names none or an overlong one. */
function linkedItem(item: string | null | undefined): string | null {
  const named = item?.trim()
  return named && named.length <= MAX_PARAM_LENGTH ? named : null
}

/**
 * Where an old link to a retired tab goes now. An Applications link: `/tools`, or
 * `/tools?app=<slug>` when it named an app (`&item=<slug>`). An LLMs link: `/settings?tab=models`,
 * or `/settings?tab=models&model=<key>` when it named a model (`&item=<key>`). Null for every other
 * link, which the Marketplace opens as before.
 */
export function retiredTabTarget(tab: string | null | undefined, item: string | null | undefined): string | null {
  const wanted = tab?.trim().toLowerCase()
  if (!wanted) return null
  const named = linkedItem(item)
  if (RETIRED_APPLICATIONS_TABS.has(wanted)) return named ? toolsAppPath(named) : TOOLS_PATH
  if (RETIRED_LLMS_TABS.has(wanted)) return named ? settingsModelPath(named) : SETTINGS_MODELS_PATH
  return null
}
