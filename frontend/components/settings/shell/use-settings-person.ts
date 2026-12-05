'use client'

/**
 * PRD-293 §4.1 — the facts that decide which sections a person has (lib/settings/sections.ts decides): their role
 * in the open workspace, whether they are the install's operator, the edition, and whether this install syncs with
 * Automatos Cloud with the Sync on.
 *
 * Null until every fact is known, so an address is never judged (and replaced) on a half-read person: the
 * workspace, the system role and, for an operator who manages the open workspace (the only person the Cloud sync
 * section can be for), whether the install syncs (on the enterprise edition, `GET /api/hosted-services`) and then
 * the Sync's status. The status is the read Settings has always made for that tab (`workspace:manage`,
 * hooks/use-cloud-sync.ts), shared with the panel. A read that fails ends the wait, with Cloud sync off.
 */
import { useMemo } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import { useSystemRole } from '@/contexts/role-context'
import { useCloudSyncStatus } from '@/hooks/use-cloud-sync'
import { useHostedServiceState } from '@/hooks/use-hosted-services'
import { isLocal, isSaaS } from '@/lib/auth-edition'
import { isEnterprise } from '@/lib/edition-name'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import type { WorkspaceRole } from '@/components/shared/page/manager-rule'
import type { SettingsEdition, SettingsPerson } from '@/lib/settings/sections'

/** The build's edition, read when a person is built. */
function buildEdition(): SettingsEdition {
  return { isSaaS, isLocal, isEnterprise }
}

interface CloudSyncGate {
  readonly on: boolean
  readonly pending: boolean
}

function useCloudSyncGate(role: WorkspaceRole | undefined, isOperator: boolean): CloudSyncGate {
  const service = useHostedServiceState('cloudSync')
  const matters = isOperator && isWorkspaceManager(role)
  const asks = matters && service.on === true
  const status = useCloudSyncStatus(asks)
  return {
    on: asks && status.data?.enabled === true,
    pending: (matters && service.pending) || (asks && status.isInitialLoading),
  }
}

export function useSettingsPerson(): SettingsPerson | null {
  const { workspace, isLoading } = useWorkspace()
  const system = useSystemRole()
  const role = workspace?.role
  const cloud = useCloudSyncGate(role, system.isAdmin)
  const pending = isLoading || system.isLoading || cloud.pending
  return useMemo(() => {
    if (pending) return null
    return { role, isOperator: system.isAdmin, edition: buildEdition(), hosted: { cloudSyncOn: cloud.on } }
  }, [pending, role, system.isAdmin, cloud.on])
}
