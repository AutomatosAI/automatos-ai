/**
 * PRD-289 Wave 1 (US-108) — nav items that need a switch the install turns on. A nav item may declare
 * `requiredFeature`; the server says on GET /api/workspaces/current whether that switch is on (`rooms`: the install's
 * ROOMS_ENABLED; every /api/rooms route answers 404 while it is off).
 *
 * Fail closed, unlike plan exposure (lib/nav-exposure.ts): until the server says the switch is on (still loading, an
 * older server, no provider) the item is hidden, so the menu never offers a page that would answer 404.
 */

/** The install switches a nav item can need. */
export type NavFeature = 'rooms'

export type NavFeatures = Readonly<Partial<Record<NavFeature, boolean>>>

/** The switches, from the workspace the provider holds (or none). */
export function navFeaturesOf(workspace: { readonly rooms?: boolean } | null | undefined): NavFeatures {
  return { rooms: workspace?.rooms === true }
}

/** Should an item that needs `required` show? Always, when it needs none. */
export function isNavFeatureOn(required: NavFeature | undefined, features: NavFeatures | null | undefined): boolean {
  if (!required) return true
  return features?.[required] === true
}
