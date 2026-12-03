'use client'

/**
 * PRD-287 §4.5 — what the Azure OpenAI block carries beside its key:
 *
 * - **Your deployments**, for an owner or admin (the routes need `workspace:manage`). They are named,
 *   changed and removed only while the workspace calls Azure on its own key ("use my key" on: the providers
 *   block says who pays, `own_key`). Otherwise the deployments already named are listed without actions,
 *   with what to do; the server refuses a write with the same rule.
 * - **This install's deployments**, for a system admin (US-307). The server refuses a write, in its own
 *   sentence, while the install cannot call Azure itself.
 */
import type { ProviderGroupInfo } from '@/components/models/model-types'
import { AzureDeployments } from './azure-deployments'
import {
  INSTALL_DEPLOYMENTS, INSTALL_DEPLOYMENTS_DESCRIPTION, KEYS_KEPT_DEPLOYMENTS, NOT_ON_OWN_KEY, YOUR_DEPLOYMENTS,
  YOUR_DEPLOYMENTS_DESCRIPTION,
} from './deployment-copy'

export const AZURE_PROVIDER = 'azure'
const OWN_KEY = 'own_key'

export interface AzureSectionsProps {
  group: ProviderGroupInfo | null
  /** An owner or admin of the workspace. */
  canManage: boolean
  /** The install keeps keys to itself (`workspace_keys` off, D14). */
  keysKept: boolean
  isSystemAdmin: boolean
}

/** Does this workspace call Azure on its own key now ("use my key" on, a key that works). */
export function onOwnAzureKey(group: ProviderGroupInfo | null): boolean {
  return Boolean(group?.callable && group.who_pays === OWN_KEY)
}

export function AzureSections({ group, canManage, keysKept, isSystemAdmin }: AzureSectionsProps) {
  const writable = canManage && !keysKept && onOwnAzureKey(group)
  const notice = writable ? null : keysKept ? KEYS_KEPT_DEPLOYMENTS : NOT_ON_OWN_KEY
  if (!canManage && !isSystemAdmin) return null
  return (
    <div className="space-y-4 border-t border-border/30 pt-3">
      {canManage && (
        <AzureDeployments scope="workspace" title={YOUR_DEPLOYMENTS} description={YOUR_DEPLOYMENTS_DESCRIPTION}
          writable={writable} notice={notice} />
      )}
      {isSystemAdmin && (
        <AzureDeployments scope="install" title={INSTALL_DEPLOYMENTS} description={INSTALL_DEPLOYMENTS_DESCRIPTION} writable />
      )}
    </div>
  )
}
