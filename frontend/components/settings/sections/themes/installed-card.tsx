'use client'

/**
 * PRD-293 US-406 — Themes' main card: every theme installed in the workspace with its marks, and for a manager its
 * actions and the update compare (A-07d's dialog, reused: the versions, the files that changed, the scan diff, and
 * Apply for the package it showed). An empty list says so in words. A reader (D29) sees the list and no control;
 * a manager whom the workspace's "who may install" leaves out is told who updates, rolls back and pins.
 * Closed, it says how many are installed and how many updates wait (PRD-315 1.15).
 */
import { useState } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { NO_INSTALLS } from '@/components/settings/themes/theme-labels'
import { UpdateCompare } from '@/components/settings/themes/update-compare'
import type { InstalledTheme, ThemeSettings } from '@/lib/api-client'
import { APPEARANCE_ANCHORS } from '@/lib/settings/sections'
import { INSTALLED_LINE, INSTALLED_TITLE, installLockedLine, installedSummary } from './copy'
import { ManageActions } from './manage-actions'
import { ITEM_LIST_CLASS, LockedLine, ThemeItem } from './theme-item'

export interface InstalledCardProps {
  readonly installs: readonly InstalledTheme[]
  readonly settings: ThemeSettings
  readonly readOnly: boolean
  readonly opening: CardOpening
}

export function InstalledCard({ installs, settings, readOnly, opening }: InstalledCardProps) {
  const [comparing, setComparing] = useState<InstalledTheme | null>(null)
  return (
    <SettingsCard
      title={INSTALLED_TITLE} description={INSTALLED_LINE} summary={installedSummary(installs)}
      id={APPEARANCE_ANCHORS.themes} testId="themes-installed" {...opening}
    >
      {installs.length === 0 ? (
        <p className="m-0 py-4 text-[13px] text-muted-foreground" data-testid="themes-none">{NO_INSTALLS}</p>
      ) : (
        <ul className={ITEM_LIST_CLASS}>
          {installs.map((install) => (
            <ThemeItem
              key={install.installId} install={install}
              actions={readOnly ? null : <ManageActions install={install} canInstall={settings.canInstall} onReviewUpdate={setComparing} />}
            />
          ))}
        </ul>
      )}
      {!readOnly && !settings.canInstall && (
        <LockedLine testId="themes-install-locked">{installLockedLine(settings.installRole)}</LockedLine>
      )}
      {!readOnly && <UpdateCompare install={comparing} onClose={() => setComparing(null)} />}
    </SettingsCard>
  )
}
