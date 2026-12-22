'use client'

/**
 * PRD-315 8.5: what is asked before an installed theme is removed from the workspace, in Settings and in the
 * Marketplace. The words are what the server does (orchestrator/services/themes/updates.py `uninstall`): the members'
 * choice of it is dropped, it stops being the default, and the looks saved for it stay. `useUninstallTheme` says why
 * when it was refused, and rejects, which keeps the question open to try again.
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useUninstallTheme } from '@/hooks/use-installed-themes'
import type { InstalledTheme } from '@/lib/api-client'

import { themeName } from './theme-labels'

const LOOKS_STAY = 'The looks saved for it are kept, and come back when the theme is added again.'
const WAS_DEFAULT = 'It stops being the workspace default, and everyone who uses it goes back to Studio.'
const WAS_NOT_DEFAULT = 'Members who use it go back to the workspace default, or to Studio when there is none.'

interface RemoveThemeQuestionProps {
  readonly install: InstalledTheme
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
}

export function RemoveThemeQuestion({ install, open, onOpenChange }: RemoveThemeQuestionProps) {
  const uninstall = useUninstallTheme()
  return (
    <DeleteConfirmation
      open={open}
      onOpenChange={onOpenChange}
      title={`Remove the theme ${themeName(install)}?`}
      description={`${install.isDefault ? WAS_DEFAULT : WAS_NOT_DEFAULT} ${LOOKS_STAY}`}
      confirmLabel="Remove"
      onConfirm={async () => { await uninstall.mutateAsync(install.installId) }}
    />
  )
}
