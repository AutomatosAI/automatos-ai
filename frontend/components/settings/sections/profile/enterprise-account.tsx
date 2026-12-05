'use client'

/**
 * PRD-293 US-403 (PRD-277 US-504) — the enterprise edition's Profile, read-only: the person's name and email
 * come from the organisation's identity provider at each sign-in, so they are changed there, and the card says
 * so. What it shows is the API's who-am-I (lib/enterprise/session-context.ts): the person, and the open
 * workspace with the person's role in it. Every row is text with who changes it; nothing here saves.
 *
 * It imports nothing that reaches the sign-in provider of the hosted edition (PRD-277 US-501).
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { PROFILE_MANAGED_NOTE } from '@/lib/enterprise/messages'
import { useEnterpriseSession } from '@/lib/enterprise/session-context'
import {
  ACCOUNT_CARD_TITLE, EMAIL_LABEL, ENTERPRISE_NAME_LABEL, MANAGED_BY_ORGANISATION, WORKSPACE_CARD_TITLE,
  WORKSPACE_NAME_LABEL, WORKSPACE_ROLE_LABEL,
} from './copy'
import { ProfileIdentity } from './profile-identity'

export function EnterpriseAccountCards() {
  const session = useEnterpriseSession()
  const person = session?.who?.person ?? null
  const workspaceId = session?.workspaceId ?? null
  const workspace = session?.who?.workspaces.find((held) => held.id === workspaceId) ?? null
  return (
    <>
      <SettingsCard alwaysOpen title={ACCOUNT_CARD_TITLE} description={PROFILE_MANAGED_NOTE} testId="profile-account">
        <ProfileIdentity name={person?.name ?? ''} email={person?.email ?? null} fallback={ACCOUNT_CARD_TITLE} />
        <SettingRow label={ENTERPRISE_NAME_LABEL} readOnly value={person?.name ?? ''}
          lockedReason={MANAGED_BY_ORGANISATION} testId="profile-name" />
        <SettingRow label={EMAIL_LABEL} readOnly value={person?.email ?? ''}
          lockedReason={MANAGED_BY_ORGANISATION} testId="profile-email" />
      </SettingsCard>
      {workspace && (
        <SettingsCard alwaysOpen title={WORKSPACE_CARD_TITLE} testId="profile-workspace">
          <SettingRow label={WORKSPACE_NAME_LABEL} readOnly value={workspace.name} testId="profile-workspace-name" />
          <SettingRow label={WORKSPACE_ROLE_LABEL} readOnly value={workspace.role ?? ''} testId="profile-workspace-role" />
        </SettingsCard>
      )}
    </>
  )
}
