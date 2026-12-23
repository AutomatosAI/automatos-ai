/**
 * PRD-270 (§5.7, one Marketplace page for everyone) — the words a signed-out visitor reads on the
 * Marketplace: the header line under "Community Marketplace" (the member's is here too), Popular in
 * place of the personal "Recommended for You", and the public detail and the visitor's tabs. Plain
 * words, no hype. The Themes storefront keeps its own (../themes/listing-format.ts,
 * ../themes/storefront/copy.ts).
 */

export const VISITOR_EYEBROW = 'Automatos AI · Marketplace'
export const ENTERPRISE_VISITOR_EYEBROW = 'Enterprise · Public catalog'
/** What the Marketplace lists, as the share card (lib/marketplace/share-card.ts) names it. Apps are not
 * here: they live on Tools & Integrations (PRD-286). Nor are models: they live on Settings → Models
 * (PRD-287). */
export const MARKETPLACE_HOLDS = 'Themes, agents, Playbooks, packages, plugins and skills'
export const VISITOR_LEDE =
  `${MARKETPLACE_HOLDS} for Automatos. Browse all of it here. To add any of it to a workspace, sign in. Hosted beta opens November 2026 · Join the waitlist.`
export const ENTERPRISE_VISITOR_LEDE =
  `${MARKETPLACE_HOLDS} shared by the community. Add any of it with one click; everything is sandboxed and reversible.`
/** Signed in, the header line under "Community Marketplace". */
export const MEMBER_LEDE =
  `${MARKETPLACE_HOLDS} shared by the community. Add any of it with one click; everything is sandboxed and reversible.`
/** The featured items: a heading, and the first word on the button that opens them (PRD-315 4.6). */
export const FEATURED_TITLE = 'Featured'
/** The strip after Featured, signed in. */
export const RECOMMENDED_TITLE = 'Recommended for You'
/** Signed out, the strip after Featured: the most added items besides the featured ones. */
export const POPULAR_TITLE = 'Popular'
/** The button that opens both, for a member and for a visitor. */
export const FEATURED_AND_RECOMMENDED = 'Featured and recommended'
export const FEATURED_AND_POPULAR = 'Featured and popular'

/** The Plugins tab, for a member and for a visitor: what it is for, and the filter that keeps all of them. */
export const PLUGINS_LINE = 'Plugins give your agents new skills and commands, shared by the community.'
export const ALL_PLUGINS = 'All plugins'

export const CATALOG_ERROR_RETRY = 'Try again'
export const CATALOG_ERROR_ENTERPRISE_HINT = "Check your connection or sign in to browse your organization's catalog."
export const CATALOG_ERROR_SAAS_HINT = 'Check your connection and try again, or sign in to browse the Marketplace.'

export function catalogErrorTitle(subject: string): string {
  return `Could not load Marketplace ${subject}`
}

export const LOADING_ITEMS = 'Loading…'
export const NO_ITEMS = 'Nothing is listed here yet.'
export const NO_ITEM_MATCHES = 'Nothing here matches your search.'

export const REQUIRED_APPS = 'Needs these apps connected'
export const IN_THIS_PACKAGE = 'In this package'
export const TAGS = 'Tags'

export function byPublisher(name: string): string {
  return `By ${name}`
}
