/**
 * PRD-279 US-303 — the edition's name and the version the API reports, as Settings shows them beside each other:
 * on Profile (every edition, components/settings/sections/profile/profile-side.tsx) and on About (the operator's).
 * The version is `version` in GET /api/system/health's answer (orchestrator/api/system.py, read through
 * apiClient): the tag's version on a release, the commit id on any other published build, `dev` on a build
 * given none.
 *
 * Only a value of that form is ever shown, so a failed read or an odd answer never puts a made-up version on
 * the page.
 */
import type { AuthEdition } from '@/lib/auth-edition'

export const EDITION_LABELS: Readonly<Record<AuthEdition, string>> = {
  local: 'Local edition',
  saas: 'Hosted edition',
  enterprise: 'Enterprise edition',
}

/** A release's version or a commit id: scripts/ci/image_matrix.py's BUILD_VERSION. */
const VERSION_SHAPE = /^[0-9A-Za-z][0-9A-Za-z.-]{0,127}$/

/** The version in an answer of GET /api/system/health, or null when it holds none of that form. */
export function reportedVersion(answer: unknown): string | null {
  if (typeof answer !== 'object' || answer === null) return null
  const version = (answer as { version?: unknown }).version
  return typeof version === 'string' && VERSION_SHAPE.test(version) ? version : null
}
