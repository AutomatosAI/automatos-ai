'use client'

/**
 * PRD-293 US-406 — a manager's actions on one installed theme: Make default (off, with the reason beside it, for code
 * nobody reviewed: the server's own rule, the row's `private`) or Clear default; Review update and Roll back, drawn
 * only for a person the workspace's "who may install" allows (the server refuses both otherwise, §4.10); and
 * Uninstall, after a second, confirming click. Each write goes through the theme hooks, which ask for step-up where
 * the server needs it, say the server's sentence on a refusal and read the list again.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON, OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { useRollbackTheme, useSetDefaultTheme, useUninstallTheme } from '@/hooks/use-installed-themes'
import type { InstalledTheme } from '@/lib/api-client'
import { UNREVIEWED_NOT_DEFAULT, canBeDefault } from '@/components/settings/themes/theme-labels'
import { CLEAR_DEFAULT, CONFIRM_UNINSTALL, MAKE_DEFAULT, REVIEW_UPDATE, ROLL_BACK, UNINSTALL } from './copy'

interface DefaultActionProps {
  readonly install: InstalledTheme
  readonly busy: boolean
  readonly onSet: (installId: string | null) => void
}

function DefaultAction({ install, busy, onSet }: DefaultActionProps) {
  if (install.isDefault) {
    return <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={busy} onClick={() => onSet(null)}>{CLEAR_DEFAULT}</Button>
  }
  const allowed = canBeDefault(install)
  return (
    <>
      <Button
        type="button" variant="outline" className={OUTLINE_BUTTON} disabled={busy || !allowed}
        title={allowed ? undefined : UNREVIEWED_NOT_DEFAULT} onClick={() => onSet(install.installId)}
      >
        {MAKE_DEFAULT}
      </Button>
      {!allowed && <span className="text-xs text-muted-foreground" data-testid="theme-default-reason">{UNREVIEWED_NOT_DEFAULT}</span>}
    </>
  )
}

export interface ManageActionsProps {
  readonly install: InstalledTheme
  /** The workspace's "who may install" allows this person (`canInstall` in GET /api/themes/settings). */
  readonly canInstall: boolean
  readonly onReviewUpdate: (install: InstalledTheme) => void
}

export function ManageActions({ install, canInstall, onReviewUpdate }: ManageActionsProps) {
  const setDefault = useSetDefaultTheme()
  const rollback = useRollbackTheme()
  const uninstall = useUninstallTheme()
  const [confirming, setConfirming] = useState(false)
  const busy = setDefault.isLoading || rollback.isLoading || uninstall.isLoading
  const onUninstall = () => (confirming ? uninstall.mutate(install.installId) : setConfirming(true))
  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="theme-manage-actions">
      <DefaultAction install={install} busy={busy} onSet={(installId) => setDefault.mutate(installId)} />
      {canInstall && install.pendingPackageId && (
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={busy} onClick={() => onReviewUpdate(install)}>
          {REVIEW_UPDATE}
        </Button>
      )}
      {canInstall && install.previousPackageId && (
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={busy} onClick={() => rollback.mutate(install.installId)}>
          {ROLL_BACK}
        </Button>
      )}
      <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} disabled={busy} onClick={onUninstall}>
        {confirming ? CONFIRM_UNINSTALL : UNINSTALL}
      </Button>
    </div>
  )
}
