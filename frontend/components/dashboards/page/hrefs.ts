/**
 * PRD-300 §5.13 (US-211, US-212) — the addresses of the dashboard pages: the Dashboards page, one dashboard, a new
 * dashboard being described and the components page. One place, so the side menu, a delete and a held draft all go to
 * the same address.
 */
export const DASHBOARDS_HREF = '/dashboards'
export const DASHBOARD_COMPONENTS_HREF = `${DASHBOARDS_HREF}/components`
/** A new dashboard, described to Auto (the side menu's "New dashboard"). */
export const NEW_DASHBOARD_HREF = `${DASHBOARDS_HREF}/new`
/** Workspace threshold & infrastructure alert history (PRD-309 Wave 3). */
export const DASHBOARD_ALERTS_HREF = `${DASHBOARDS_HREF}/alerts`

/** One dashboard's page. */
export function dashboardHref(id: string): string {
  return `${DASHBOARDS_HREF}/${encodeURIComponent(id)}`
}
