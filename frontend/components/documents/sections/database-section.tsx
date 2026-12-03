'use client'

import { useState } from 'react'

import { AddDatabaseModal } from '@/components/knowledge/AddDatabaseModal'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useDatabaseKnowledge } from '@/hooks/use-database-knowledge'

import { DatabaseSourcesCard } from './database-sources-card'
import { DEFAULT_DATABASE_TAB, DatabaseTabs } from './database-tabs'

/**
 * PRD-291 §4.10 — the Database section (`/documents/database`): the connected sources, then its six tabs. Its tab,
 * the chosen source and its dialogs live here, so they hold while the person stays in the section. Moved from
 * document-management.tsx.
 */
export function DatabaseSection() {
  const {
    sources: databaseSources,
    templates,
    loading: dbLoading,
    deleteSource,
    syncSchema,
    getSchemaMetadata,
    fetchSources: refreshDatabaseSources,
  } = useDatabaseKnowledge()
  const [databaseTab, setDatabaseTab] = useState(DEFAULT_DATABASE_TAB)
  const [showAddDatabaseModal, setShowAddDatabaseModal] = useState(false)
  const [sourceToDelete, setSourceToDelete] = useState<{ id: number; name: string } | null>(null)

  // PRD-160 S4: one source selection shared across all six Database tabs
  // (previously every tab hardcoded databaseSources[0]).
  const [selectedDbSourceId, setSelectedDbSourceId] = useState<number | null>(null)
  const sources = databaseSources || []
  const activeDbSource = sources.find((s) => String(s.id) === String(selectedDbSourceId)) || sources[0]

  return (
    <div className="space-y-6">
      {/* Database Knowledge Header */}
      <DatabaseSourcesCard
        sources={sources}
        loading={dbLoading}
        activeId={activeDbSource?.id}
        onSelect={setSelectedDbSourceId}
        onSync={(id) => void syncSchema(id)}
        onAdd={() => setShowAddDatabaseModal(true)}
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
        isOpen={showAddDatabaseModal}
        onClose={() => setShowAddDatabaseModal(false)}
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
