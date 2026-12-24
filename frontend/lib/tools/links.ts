/**
 * PRD-286 — a link to one app on Tools & Integrations: `/tools?app=<slug>`, where the slug is the
 * app's name in lower case (`gmail`). The page opens that app's details popup, whether the app is
 * connected or in the catalogue. Old Marketplace links (`/marketplace?tab=tools&item=<slug>`) are
 * sent here (D1, app/marketplace/page.tsx).
 */

export const TOOLS_PATH = '/tools'
export const TOOLS_APP_PARAM = 'app'
export const TOOLS_QUERY_PARAM = 'q'

/** An app's slug: its name in lower case. */
export function appSlug(appName: string): string {
  return appName.trim().toLowerCase()
}

/** `/tools?app=<slug>`. */
export function toolsAppPath(appName: string): string {
  return `${TOOLS_PATH}?${new URLSearchParams({ [TOOLS_APP_PARAM]: appSlug(appName) })}`
}

/** `/tools?q=<query>` — opens Tools & Integrations with the unified search filled in (PRD-318 US-301). */
export function toolsSearchPath(query: string): string {
  const trimmed = query.trim()
  if (!trimmed) return TOOLS_PATH
  return `${TOOLS_PATH}?${new URLSearchParams({ [TOOLS_QUERY_PARAM]: trimmed })}`
}
