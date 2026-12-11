/**
 * PRD-300 §5.10, §5.13 (US-217) — what the history reads from its answer, pure:
 * - a version's number: the history answers every version, newest first, and keeps every save, so the oldest is
 *   version 1 and the newest the count;
 * - which comparison a version's Compare opens: the compare route puts the version shown now beside the one shown
 *   before it ("previous") or beside the one that waits ("waiting"), and nothing else, so a version that waits
 *   compares with the one shown now, the one shown now with the one shown before it (when there is one), and any
 *   other version has no Compare.
 */
import type { CompareDashboardAgainst } from '@/hooks/use-dashboard-history'
import type { VersionRow } from '@/lib/dashboards/types'

/** The version's number, 1 for the oldest; null for a version the history does not hold. */
export function versionNumberOf(versions: readonly VersionRow[], versionId: string | null): number | null {
  if (versionId === null) return null
  const at = versions.findIndex((row) => row.version === versionId)
  return at < 0 ? null : versions.length - at
}

/** The comparison a version's Compare opens, or null when the compare route cannot put it beside another. */
export function compareFor(row: VersionRow, versions: readonly VersionRow[]): CompareDashboardAgainst | null {
  if (row.status === 'waiting') return 'waiting'
  if (row.status === 'shown' && versions.some((other) => other.status === 'replaced')) return 'previous'
  return null
}
