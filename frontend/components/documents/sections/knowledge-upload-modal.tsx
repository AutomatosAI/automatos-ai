'use client'

import type { ComponentProps } from 'react'
import { Cloud, Upload } from 'lucide-react'

import { useCloudConnections } from '@/hooks/use-cloud-storage'

import { AUTOMATOS_STORAGE_NAME } from '../library/library-copy'
import { driveBrand } from '../library/storage-sources'
import { UploadProviderModal } from '../upload-provider-modal'

import type { DocumentUpload } from './use-document-upload'

type UploadProvider = ComponentProps<typeof UploadProviderModal>['providers'][number]

interface KnowledgeUploadModalProps {
  readonly open: boolean
  readonly onClose: () => void
  readonly onUpload: DocumentUpload['uploadFiles']
}

/**
 * The Upload Documents dialog, offering Automatos storage and each connected cloud app. The head's button, the
 * Library and Processing all open it. Moved from document-management.tsx.
 */
export function KnowledgeUploadModal({ open, onClose, onUpload }: KnowledgeUploadModalProps) {
  const { data: cloudConnections = [] } = useCloudConnections()
  const providers: UploadProvider[] = [
    // Manual upload provider
    {
      id: 'manual',
      name: AUTOMATOS_STORAGE_NAME,
      type: 'manual',
      icon: Upload,
      color: 'text-info',
      connected: true,
    },
    // Cloud providers from connections
    ...cloudConnections.map((conn) => ({
      id: `cloud-${conn.id}`,
      name: driveBrand(conn.app_name).name,
      type: conn.app_name.toLowerCase() as UploadProvider['type'],
      icon: Cloud,
      color: 'text-success',
      connected: true,
      connectionId: conn.id,
    })),
  ]

  return (
    <UploadProviderModal
      open={open}
      onClose={onClose}
      providers={providers}
      // Every provider uploads to Automatos storage: an upload straight to a cloud provider is not built, as before.
      onUpload={(files, _providerId, _connectionId, teamAccess) => onUpload(files, teamAccess)}
    />
  )
}
