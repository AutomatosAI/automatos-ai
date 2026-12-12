'use client'

/**
 * PRD-273 US-273-08 — Settings → Move workspace (Workspace group, owners & admins only).
 *
 * Export is available on every edition; Import controls render only when the server reports
 * `capabilities.import_enabled === true` (self-hosted local & enterprise editions, hidden on
 * hosted Automatos Cloud in v1 per §8-Q8). Non-managers see nothing and trigger zero API calls.
 */
import { useQuery } from '@tanstack/react-query'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import { getMoveCapabilities, moveErrorMessage } from '@/lib/workspace-move/api'
import { FAILED_LOAD_DETAIL } from './copy'
import { ExportCard } from './export-card'
import { ImportCard } from './import-card'

const LOADING_CARDS: LoadingCards = { main: 2, side: 0 }

export function MoveWorkspaceSection({ readOnly }: SectionBodyProps) {
  const { workspace } = useWorkspace()
  const isManager = isWorkspaceManager(workspace?.role) && !readOnly

  const capabilities = useQuery({
    queryKey: ['workspace-move', 'capabilities', workspace?.id ?? 'current'],
    queryFn: getMoveCapabilities,
    enabled: isManager,
  })

  if (!isManager) return null

  const data = capabilities.data
  const failMessage = capabilities.isError ? moveErrorMessage(capabilities.error, FAILED_LOAD_DETAIL) : FAILED_LOAD_DETAIL

  return (
    <SectionFrame
      section="move-workspace"
      readOnly={false}
      read={sectionReadOf([capabilities], failMessage)}
      loadingCards={LOADING_CARDS}
      main={
        data ? (
          <div key={workspace?.id ?? 'current'} className="flex flex-col gap-5">
            <ExportCard workspaceId={workspace?.id ?? 'current'} storageConfigured={data.storage_configured} />
            {data.import_enabled && (
              <ImportCard workspaceId={workspace?.id ?? 'current'} maxUploadMb={data.max_upload_mb} />
            )}
          </div>
        ) : null
      }
    />
  )
}
