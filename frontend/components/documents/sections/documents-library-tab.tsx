'use client'

import type { ComponentProps } from 'react'
import { Cloud, Upload } from 'lucide-react'

import { Card } from '@/components/ui/card'
import { useCloudConnections } from '@/hooks/use-cloud-storage'
import { useDocumentTotals } from '@/hooks/use-document-lists'

import { ProviderCards } from '../provider-cards'

import type { OpenedProvider } from './document-provider-view'

type CardProvider = ComponentProps<typeof ProviderCards>['providers'][number]

interface DocumentsLibraryTabProps {
  /** The page's team filter, or null for all teams: the storage card counts the documents it lists. */
  readonly team: string | null
  readonly onOpenProvider: (provider: OpenedProvider) => void
}

/** The Library tab: Automatos storage and each connected cloud app, as cards. Moved from document-management.tsx. */
export function DocumentsLibraryTab({ team, onOpenProvider }: DocumentsLibraryTabProps) {
  const { data: totals } = useDocumentTotals(team)
  const { data: cloudConnections = [], isLoading: cloudConnectionsLoading, error: cloudConnectionsError } = useCloudConnections()

  return (
    <>
      {/* Loading / Error States */}
      {cloudConnectionsLoading && (
        <Card className="glass-card p-4">
          <p className="text-sm text-muted-foreground">Loading cloud connections...</p>
        </Card>
      )}
      {cloudConnectionsError && (
        <Card className="glass-card p-4 border-destructive/20">
          <p className="text-sm text-destructive">Error loading connections: {cloudConnectionsError instanceof Error ? cloudConnectionsError.message : String(cloudConnectionsError)}</p>
        </Card>
      )}
      {!cloudConnectionsLoading && cloudConnections.length === 0 && (
        <Card className="glass-card p-4 border-warning/20">
          <p className="text-sm text-warning">
            No cloud connections found. Connect Google Drive or Dropbox in{' '}
            <a href="/tools" className="underline font-medium">Tools</a> to see them here.
          </p>
        </Card>
      )}

      {/* Provider Cards */}
      <ProviderCards
        providers={[
          {
            id: 'manual',
            name: 'Automatos Storage',
            type: 'manual',
            icon: Upload,
            color: 'text-info',
            connected: true,
            stats: {
              documentCount: totals?.total,
              chunkCount: totals?.chunks,
              syncStatus: 'idle',
            }
          },
          ...cloudConnections.map((conn) => ({
            id: `cloud-${conn.id}`,
            name: conn.app_name,
            type: conn.app_name.toLowerCase() as CardProvider['type'],
            icon: Cloud,
            color: 'text-success',
            connected: true,
            connectionId: conn.id,
            rootFolder: conn.root_folder_path,
            stats: {
              documentCount: conn.total_documents_synced,
              chunkCount: 0,
              lastSyncedAt: conn.last_successful_sync
                ? new Date(conn.last_successful_sync).toLocaleString()
                : undefined,
              syncStatus: 'idle' as const,
              rootFolder: conn.root_folder_path
            }
          }))
        ]}
        onProviderClick={(provider) => onOpenProvider(provider)}
      />
    </>
  )
}
