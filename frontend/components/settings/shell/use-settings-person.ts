'use client'

/**
 * PRD-293 §4.1 — the facts that decide which sections a person has (lib/settings/sections.ts decides): their role
 * in the open workspace, whether they are the install's operator, what the install's edition offers, and whether
 * the Sync with Automatos Cloud is on.
 *
 * Null until every fact is known, so an address is never judged (and replaced) on a half-read person: the
 * workspace (its first read only: a save that reads the workspace again keeps the person, so the page and what is
 * typed in it stay; the role follows once the new read lands), the system role, the server's edition read (./use-settings-edition.ts, US-213; while it fails the
 * person stays unknown and the page shows its failed state) and, for an operator who manages the open workspace
 * on an edition that calls the Sync (the only person the Cloud sync section can be for), the Sync's status. The
 * status is the read Settings has always made for that section (`workspace:manage`, hooks/use-cloud-sync.ts),
 * shared with the section. A status read that fails ends the wait, with Cloud sync off.
 */
import { useMemo } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import { useSystemRole } from '@/contexts/role-context'
import { useCloudSyncStatus } from '@/hooks/use-cloud-sync'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import type { WorkspaceRole } from '@/components/shared/page/manager-rule'
import type { SettingsEdition, SettingsPerson } from '@/lib/settings/sections'

import { useSettingsEdition } from './use-settings-edition'

interface CloudSyncGate {
  readonly on: boolean
  readonly pending: boolean
}

function useCloudSyncGate(edition: SettingsEdition | undefined, role: WorkspaceRole | undefined, isOperator: boolean): CloudSyncGate {
  const asks = isOperator && isWorkspaceManager(role) && edition?.cloudSync === true
  const status = useCloudSyncStatus(asks)
  return {
    on: asks && status.data?.enabled === true,
    pending: asks && status.isInitialLoading,
  }
}

export function useSettingsPerson(): SettingsPerson | null {
  const { workspace, isLoading } = useWorkspace()
  const firstRead = isLoading && !workspace
  const system = useSystemRole()
  const edition = useSettingsEdition().facts
  const role = workspace?.role
  const cloud = useCloudSyncGate(edition, role, system.isAdmin)
  const pending = firstRead || system.isLoading || edition === undefined || cloud.pending
  return useMemo(() => {
    if (pending || edition === undefined) return null
    return { role, isOperator: system.isAdmin, edition, hosted: { cloudSyncOn: cloud.on } }
  }, [pending, role, system.isAdmin, edition, cloud.on])
}
