'use client'

/**
 * PRD-270 US-270-05b, PRD-277 US-704, PRD-293 US-411 — Settings → Cloud sync (Platform, the operator's): where this
 * install syncs from, what it holds from Automatos Cloud, the last Sync and Sync now. Nothing here is a setting, so
 * the frame draws no Save bar; the Sync is turned off outside the page (the turn-off line says how).
 *
 * The status is asked only where this install syncs (`useHostedService('cloudSync')`, by edition and setting,
 * never by role) and by a workspace owner or admin (the routes' `workspace:manage`); otherwise the section draws
 * nothing and asks nothing. It is the same read Settings makes to decide whether the section is listed
 * (shell/use-settings-person.ts). A status that never answered is the failed card with Retry and the server's
 * sentence; a later failed re-read keeps the last status, its facts and Sync now.
 */
import type { UseQueryResult } from '@tanstack/react-query'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import { useCloudSyncStatus } from '@/hooks/use-cloud-sync'
import { useHostedService } from '@/hooks/use-hosted-services'
import type { CloudSyncStatus } from '@/lib/marketplace/cloud-sync'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { LastSyncCard, SyncSourceCard } from './cloud-sync-cards'
import { FAILED_DETAIL } from './copy'

const LOADING_CARDS: LoadingCards = { main: 1, side: 1 }

/** The Sync's status, asked only where this install syncs, by a workspace owner or admin. */
function useCloudAccess(): { asks: boolean; status: UseQueryResult<CloudSyncStatus> } {
  const { workspace } = useWorkspace()
  const asks = useHostedService('cloudSync') === true && isWorkspaceManager(workspace?.role)
  return { asks, status: useCloudSyncStatus(asks) }
}

/** The failed card's sentence: the server's own, then what keeps working. */
function failedDetail(status: UseQueryResult<CloudSyncStatus>): string {
  return status.isError ? `${themeErrorMessage(status.error)} ${FAILED_DETAIL}` : FAILED_DETAIL
}

export function CloudSyncSection({ readOnly }: SectionBodyProps) {
  const { asks, status } = useCloudAccess()
  const bringsItems = useHostedService('cloudItems') === true
  if (!asks) return null
  const data = status.data
  return (
    <SectionFrame
      section="cloud-sync" readOnly={readOnly} read={sectionReadOf([status], failedDetail(status))}
      loadingCards={LOADING_CARDS}
      main={data ? <SyncSourceCard status={data} bringsItems={bringsItems} /> : null}
      side={data?.enabled ? <LastSyncCard status={data} readOnly={readOnly} /> : null}
    />
  )
}
