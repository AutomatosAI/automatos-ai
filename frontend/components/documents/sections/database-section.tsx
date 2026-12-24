'use client'

import { useState } from 'react'

import { AddDatabaseModal } from '@/components/knowledge/AddDatabaseModal'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import { useDatabaseKnowledge } from '@/hooks/use-database-knowledge'

import { DatabaseSourcesCard } from './database-sources-card'
import type { DatabaseAddPermission } from './knowledge-head-actions'
import { DATABASE_TAB_IDS, DEFAULT_DATABASE_TAB, DatabaseTabs } from './database-tabs'
import { keptOneOf, useKeptChoice } from './use-kept-choice'

interface DatabaseSectionProps {
  /** Whether the dialog that adds a database is open: the page's head opens it (PRD-315 4.13). */
  readonly adding: boolean
  readonly onAddingChange: (open: boolean) => void
}

/**
 * PRD-291 §4.10 — the Database section (`/documents/database`): the connected sources, then its six tabs. Moved from
 * document-management.tsx. Its open tab and the chosen source are kept across a move between sections, per workspace,
 * for as long as the app is open (use-kept-choice.ts), as they were while the page stayed mounted: a kept source that
 * no longer exists falls back to the first, a kept tab that is not one of the six to SQL Explorer. Its dialogs reset on
 * a move.
 */
export function DatabaseSection({ adding, onAddingChange }: DatabaseSectionProps) {
  const { workspace, isLoading: workspaceLoading } = useWorkspace()
  const workspaceId = workspace?.id
  const addPermission: DatabaseAddPermission = workspaceLoading
    ? 'unknown'
    : isWorkspaceManager(workspace?.role)
      ? 'yes'
      : 'no'
  const {
    sources: databaseSources,
    templates,
    loading: dbLoading,
    deleteSource,
    syncSchema,
    getSchemaMetadata,
    fetchSources: refreshDatabaseSources,
  } = useDatabaseKnowledge()
  const [keptTab, setDatabaseTab] = useKeptChoice('database-tab', workspaceId)
  const databaseTab = keptOneOf(keptTab, DATABASE_TAB_IDS, DEFAULT_DATABASE_TAB)
  const [sourceToDelete, setSourceToDelete] = useState<{ id: number; name: string } | null>(null)

  // PRD-160 S4: one source selection shared across all six Database tabs
  // (previously every tab hardcoded databaseSources[0]).
  const [selectedDbSourceId, keepDbSourceId] = useKeptChoice('database-source', workspaceId)
  const sources = databaseSources || []
  const activeDbSource = sources.find((s) => String(s.id) === selectedDbSourceId) || sources[0]

  return (
    <div className="space-y-6">
      {/* Database Knowledge Header */}
      <DatabaseSourcesCard
        sources={sources}
        loading={dbLoading}
        activeId={activeDbSource?.id}
        addPermission={addPermission}
        onSelect={(id) => keepDbSourceId(String(id))}
        onSync={(id) => void syncSchema(id)}
        onAdd={() => onAddingChange(true)}
        onDelete={setSourceToDelete}
      />

      {/* Sub-tabs for Database Features */}
      <DatabaseTabs
        tab={databaseTab}
        onTabChange={setDatabaseTab}
        sources={sources}
        active={activeDbSource}
        templates={templates}
        getSchemaMetadata={getSchemaMetadata}
        onSourceDeleted={refreshDatabaseSources}
      />

      {/* Add Database Modal: the sources are fetched again after one is added */}
      <AddDatabaseModal
        isOpen={addPermission === 'yes' && adding}
        onClose={() => onAddingChange(false)}
        onSuccess={() => refreshDatabaseSources()}
      />

      <DeleteConfirmation
        open={!!sourceToDelete}
        onOpenChange={(open) => !open && setSourceToDelete(null)}
        title="Delete database source?"
        itemName={sourceToDelete ? `the database source "${sourceToDelete.name}"` : undefined}
        onConfirm={async () => {
          if (sourceToDelete) await deleteSource(sourceToDelete.id)
        }}
      />
    </div>
  )
}
