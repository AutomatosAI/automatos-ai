'use client'

import type { ComponentProps } from 'react'
import { Cloud, Upload } from 'lucide-react'

import { useCloudConnections } from '@/hooks/use-cloud-storage'

import { UploadProviderModal } from '../upload-provider-modal'

type UploadProvider = ComponentProps<typeof UploadProviderModal>['providers'][number]

interface KnowledgeUploadModalProps {
  readonly open: boolean
  readonly onClose: () => void
  readonly onUpload: ComponentProps<typeof UploadProviderModal>['onUpload']
}

/**
 * The Upload Documents dialog, offering Automatos storage and each connected cloud app. The head and the Documents
 * section both open it. Moved from document-management.tsx.
 */
export function KnowledgeUploadModal({ open, onClose, onUpload }: KnowledgeUploadModalProps) {
  const { data: cloudConnections = [] } = useCloudConnections()
  const providers: UploadProvider[] = [
    // Manual upload provider
    {
      id: 'manual',
      name: 'Automatos Storage',
      type: 'manual',
      icon: Upload,
      color: 'text-info',
      connected: true,
    },
    // Cloud providers from connections
    ...cloudConnections.map((conn) => ({
      id: `cloud-${conn.id}`,
      name: conn.app_name,
      type: conn.app_name.toLowerCase() as UploadProvider['type'],
      icon: Cloud,
      color: 'text-success',
      connected: true,
      connectionId: conn.id,
    })),
  ]

  return <UploadProviderModal open={open} onClose={onClose} providers={providers} onUpload={onUpload} />
}
