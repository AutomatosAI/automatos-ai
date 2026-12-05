'use client'

/**
 * PRD-293 US-403, US-406 — the marks on an installed theme, in Theme and in Themes, as chips: signed by Automatos or
 * private and not reviewed (QB-24: `invalid` is never signed), the workspace default, an update waiting with its
 * version, "Needs update" for a clone whose core page changed, the pinned version, and "Updates itself; pin to
 * hold" on an unpinned Marketplace install. Every state is in words; a chip's tone only supports it.
 */
import type { ReactNode } from 'react'

import { StateChip } from '@/components/settings/parts/chips'
import type { InstalledTheme } from '@/lib/api-client'
import {
  DEFAULT_BADGE,
  NEEDS_UPDATE,
  NEEDS_UPDATE_HINT,
  PRIVATE_NOT_REVIEWED,
  SIGNED_BY_AUTOMATOS,
  UPDATE_AVAILABLE,
  UPDATES_ITSELF,
  UPDATES_ITSELF_HINT,
  isPrivateNotReviewed,
  isSignedByAutomatos,
  updatesItself,
} from '@/components/settings/themes/theme-labels'
import { pinnedTo } from './copy'

function updateAvailableWords(pendingVersion: string | null): string {
  return pendingVersion ? `${UPDATE_AVAILABLE} · ${pendingVersion}` : UPDATE_AVAILABLE
}

/** A chip with a longer sentence on hover. */
function Hinted({ hint, testId, children }: { readonly hint: string; readonly testId: string; readonly children: ReactNode }) {
  return <span title={hint} data-testid={testId} className="inline-flex">{children}</span>
}

function ReviewMark({ install }: { readonly install: InstalledTheme }) {
  if (isSignedByAutomatos(install)) {
    return <StateChip tone="info" testId="theme-signed-by-automatos">{SIGNED_BY_AUTOMATOS}</StateChip>
  }
  return isPrivateNotReviewed(install) ? <StateChip tone="warning">{PRIVATE_NOT_REVIEWED}</StateChip> : null
}

export function ThemeMarks({ install }: { readonly install: InstalledTheme }) {
  return (
    <span className="flex flex-wrap gap-1.5" data-testid="theme-marks">
      <ReviewMark install={install} />
      {install.isDefault && <StateChip tone="info">{DEFAULT_BADGE}</StateChip>}
      {install.pendingPackageId && <StateChip tone="info">{updateAvailableWords(install.pendingVersion)}</StateChip>}
      {install.needsUpdate && (
        <Hinted hint={NEEDS_UPDATE_HINT} testId="theme-needs-update"><StateChip tone="warning">{NEEDS_UPDATE}</StateChip></Hinted>
      )}
      {install.pinnedVersion && <StateChip tone="resting">{pinnedTo(install.pinnedVersion)}</StateChip>}
      {updatesItself(install) && (
        <Hinted hint={UPDATES_ITSELF_HINT} testId="theme-updates-itself"><StateChip tone="resting">{UPDATES_ITSELF}</StateChip></Hinted>
      )}
    </span>
  )
}
