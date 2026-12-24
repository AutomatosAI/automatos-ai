'use client'

/**
 * PRD-261 A-07d — the workspace's installed themes and the member's choice among them.
 *
 * "Use this theme" chooses through the one chooser the theme menu and ⌘K share (choose-install.tsx):
 * a private version this member has not opted in to opens the opt-in dialog first (with the row as
 * it was when clicked; a 404/409 closes it so a retry starts from the refetched row); once the
 * server recorded it, the choice is stored and the page reloads into the theme. Every member sees
 * the list and the choice; the manage actions show only for `workspace:manage`, and Review update and Roll back
 * only once the theme settings say this person may install.
 */
import { useState } from 'react'

import { useActiveThemeChoice, useInstalledThemes, useThemeSettings } from '@/hooks/use-installed-themes'
import type { InstalledTheme } from '@/lib/api-client'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { useChooseInstall } from './choose-install'
import { InstalledRow } from './installed-row'
import type { InstalledRowDecoration } from './installed-row'
import { MEMBERS_SEE_ONLY, NO_INSTALLS } from './theme-labels'
import { UpdateCompare } from './update-compare'

const STACKED_ROWS = 'space-y-2'
const UNDECORATED: InstalledRowDecoration = {}

interface InstalledListProps {
  readonly canManage: boolean
  /** Per row, the Marketplace storefront's thumbnail and notice (installed-row.tsx); Settings passes none. */
  readonly decorate?: (install: InstalledTheme) => InstalledRowDecoration
  /** The rows' layout; stacked unless the caller lays them out (the storefront's grid). */
  readonly listClassName?: string
}

export function InstalledList({ canManage, decorate, listClassName = STACKED_ROWS }: InstalledListProps) {
  const installed = useInstalledThemes()
  const active = useActiveThemeChoice()
  const canInstall = useThemeSettings().data?.canInstall ?? false
  const { chooseInstall, choosing } = useChooseInstall()
  const [comparing, setComparing] = useState<InstalledTheme | null>(null)

  if (installed.isLoading) return <p className="text-sm text-muted-foreground">Loading themes…</p>
  if (installed.isError) return <p className="text-sm text-destructive">{themeErrorMessage(installed.error)}</p>
  const installs = installed.data ?? []

  return (
    <div className="space-y-3">
      {installs.length === 0 ? (
        <p className="text-sm text-muted-foreground">{NO_INSTALLS}</p>
      ) : (
        <ul className={listClassName}>
          {installs.map((install) => (
            <InstalledRow
              key={install.installId}
              {...(decorate ? decorate(install) : UNDECORATED)}
              install={install}
              canManage={canManage}
              canInstall={canInstall}
              inUse={active.data === install.installId}
              choosing={choosing}
              onUse={chooseInstall}
              onReviewUpdate={setComparing}
            />
          ))}
        </ul>
      )}
      {!canManage && <p className="text-xs text-muted-foreground">{MEMBERS_SEE_ONLY}</p>}
      {canManage && <UpdateCompare install={comparing} onClose={() => setComparing(null)} />}
    </div>
  )
}
