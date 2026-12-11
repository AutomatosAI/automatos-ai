/**
 * PRD-300 §5.13 (US-211, US-212) — the addresses of the dashboard pages: the list, one dashboard and the components
 * page. One place, so a card, the bar and a delete all go to the same address.
 */
export const DASHBOARDS_HREF = '/dashboards'
export const DASHBOARD_COMPONENTS_HREF = `${DASHBOARDS_HREF}/components`

/** One dashboard's page. */
export function dashboardHref(id: string): string {
  return `${DASHBOARDS_HREF}/${encodeURIComponent(id)}`
}
