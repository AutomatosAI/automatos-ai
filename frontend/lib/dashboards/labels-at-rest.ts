/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — the words of a dashboard at rest: the Edit button
 * beside its title and Done while editing, the "⋯" menu's facts, a starting point drawn before anything is saved, and
 * the side menu's "New dashboard". Plain, short, no exclamation marks; the canonical terms (Auto).
 */

/** The button beside a dashboard's title: turns on editing (the tile frames and the Tell Auto bar). */
export const EDIT = 'Edit'
/** The same button while editing: ends it. */
export const DONE = 'Done'
/** The "⋯" menu's heading over who made the dashboard, who can see it and when it was refreshed. */
export const ABOUT_THIS_DASHBOARD = 'About this dashboard'

/** The slim line above a starting point drawn on a first visit. */
export const STARTING_POINT = 'This is a starting point.'
export const SAVE_IT = 'Save it'
export const EDIT_IT = 'Edit it'
export const DESCRIBE_A_NEW_DASHBOARD = 'Describe a new dashboard'

/** The side menu's last sub-entry under Dashboards, and the title of the page it opens. */
export const NEW_DASHBOARD = 'New dashboard'
/** The side menu's workspace alerts sub-entry under Dashboards (workspace:manage, PRD-309 Wave 3). */
export const DASHBOARD_ALERTS = 'Alerts'
export function dashboardAlertsLabel(firingCount: number): string {
  return firingCount > 0 ? `${DASHBOARD_ALERTS} (${firingCount})` : DASHBOARD_ALERTS
}
