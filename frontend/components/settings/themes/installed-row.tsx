'use client'

/**
 * PRD-261 A-07d — one installed theme: its badges (PRD §5: "Private · not reviewed", default,
 * update available, "needs update" for a clone whose core page changed, pinned, "Updates itself; pin
 * to hold" for an unpinned Marketplace install (publish contract D1), revoked), "Use
 * this theme" for every member, and the manage actions only for `workspace:manage`: the ones Settings
 * draws (sections/themes/manage-actions.tsx), with update and rollback only for who may install.
 *
 * C-05k: a package whose signature an active Automatos key verifies (`signature.state`
 * `verified`, signed_upload.signature_view) shows "Signed by Automatos" in place of "Private · not
 * reviewed" (QB-24); `invalid` never does.
 */
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ManageActions } from '@/components/settings/sections/themes/manage-actions'
import type { InstalledTheme } from '@/lib/api-client'

import {
  DEFAULT_BADGE,
  IN_USE,
  NEEDS_UPDATE,
  NEEDS_UPDATE_HINT,
  PRIVATE_NOT_REVIEWED,
  SIGNED_BY_AUTOMATOS,
  UPDATE_AVAILABLE,
  UPDATES_ITSELF,
  UPDATES_ITSELF_HINT,
  isDisabled,
  isPrivateNotReviewed,
  isSignedByAutomatos,
  themeName,
  updatesItself,
} from './theme-labels'

export const USE_THEME = 'Use this theme'

function RowBadges({ install }: { install: InstalledTheme }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {isSignedByAutomatos(install) ? (
        <Badge variant="secondary" data-testid="theme-signed-by-automatos">{SIGNED_BY_AUTOMATOS}</Badge>
      ) : (
        isPrivateNotReviewed(install) && <Badge variant="secondary">{PRIVATE_NOT_REVIEWED}</Badge>
      )}
      {install.isDefault && <Badge>{DEFAULT_BADGE}</Badge>}
      {install.pendingPackageId && (
        <Badge variant="outline">
          {UPDATE_AVAILABLE}
          {install.pendingVersion ? ` · ${install.pendingVersion}` : ''}
        </Badge>
      )}
      {install.needsUpdate && (
        <Badge variant="destructive" title={NEEDS_UPDATE_HINT} data-testid="theme-needs-update">
          {NEEDS_UPDATE}
        </Badge>
      )}
      {install.pinnedVersion && <Badge variant="outline">Pinned to {install.pinnedVersion}</Badge>}
      {updatesItself(install) && (
        <Badge variant="outline" title={UPDATES_ITSELF_HINT} data-testid="theme-updates-itself">
          {UPDATES_ITSELF}
        </Badge>
      )}
    </div>
  )
}

/**
 * What the Marketplace's Themes storefront adds to a row: a thumbnail before the name, and a notice
 * under the badges ("Official x.y.z is listed" with its View). Settings passes neither.
 */
export interface InstalledRowDecoration {
  readonly leading?: ReactNode
  readonly extra?: ReactNode
}

interface InstalledRowProps extends InstalledRowDecoration {
  readonly install: InstalledTheme
  readonly canManage: boolean
  /** The workspace's "who may install" allows this person (`canInstall` in GET /api/themes/settings). */
  readonly canInstall: boolean
  /** The member's current choice is this install. */
  readonly inUse: boolean
  readonly choosing: boolean
  readonly onUse: (install: InstalledTheme) => void
  readonly onReviewUpdate: (install: InstalledTheme) => void
}

export function InstalledRow(props: InstalledRowProps) {
  const { install, canManage, canInstall, inUse, choosing, onUse, onReviewUpdate, leading, extra } = props
  return (
    <li className="space-y-3 rounded-xl border border-border/50 px-4 py-3" data-testid={`installed-theme-${install.installId}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-3">
          {leading}
          <div className="min-w-0 space-y-1">
            <p className="font-medium text-foreground">
              {themeName(install)} <span className="text-xs text-muted-foreground">{install.version}</span>
            </p>
            <p className="truncate font-mono text-xs text-muted-foreground">{install.themeId}</p>
            <RowBadges install={install} />
            {install.revoked && <p className="text-xs text-destructive">{install.revoked.reason}</p>}
            {extra}
          </div>
        </div>
        {inUse ? (
          <Badge>{IN_USE}</Badge>
        ) : (
          <Button size="sm" disabled={choosing || isDisabled(install)} onClick={() => onUse(install)}>
            {USE_THEME}
          </Button>
        )}
      </div>
      {canManage && <ManageActions install={install} canInstall={canInstall} onReviewUpdate={onReviewUpdate} />}
    </li>
  )
}
