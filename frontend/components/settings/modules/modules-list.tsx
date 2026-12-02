'use client'

/**
 * PRD-288 Wave 1 (US-106) — the list of modules, built like the installed themes list
 * (themes/installed-list.tsx): one row each, then, for a member who cannot change them, who can.
 * Loading, empty and error use the shared states.
 *
 * A module key's secret is shown here, once, in the API keys' own "created" dialog: the row that
 * minted it swaps "Switch on" for "Switch off" as soon as it reloads, so the secret lives above it.
 */
import { useState } from 'react'
import { Package } from 'lucide-react'

import { EmptyState, ErrorState, LoadingState } from '@/components/shared'
import { useModules } from '@/hooks/use-modules'
import { KEY_CREATED_NOTE, KEY_CREATED_TITLE, MEMBERS_SEE_ONLY, NO_MODULES, NO_MODULES_HINT } from '@/lib/modules/labels'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { CreatedKeyDialog } from '../api-keys/created-key-dialog'
import { ModuleRowItem } from './module-row'

interface ModulesListProps {
  readonly canManage: boolean
}

export function ModulesList({ canManage }: ModulesListProps) {
  const modules = useModules()
  const [secret, setSecret] = useState<string | null>(null)

  if (modules.isLoading) return <LoadingState label="Loading modules…" />
  // A failed reload keeps the rows it has (and a secret being shown); only a first read that failed shows the error.
  if (modules.isError && !modules.data) {
    return <ErrorState description={themeErrorMessage(modules.error)} onRetry={() => void modules.refetch()} />
  }
  const rows = modules.data ?? []

  return (
    <section aria-label="Modules" className="space-y-3">
      {rows.length === 0 ? (
        <EmptyState icon={Package} title={NO_MODULES} description={NO_MODULES_HINT} />
      ) : (
        <ul className="space-y-2">
          {rows.map((row) => (
            <ModuleRowItem key={row.id} row={row} canManage={canManage} onKeyMinted={setSecret} />
          ))}
        </ul>
      )}
      {!canManage && <p className="text-xs text-muted-foreground">{MEMBERS_SEE_ONLY}</p>}
      <CreatedKeyDialog
        createdKey={secret}
        onClose={() => setSecret(null)}
        title={KEY_CREATED_TITLE}
        description={KEY_CREATED_NOTE}
      />
    </section>
  )
}
