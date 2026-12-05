'use client'

/**
 * PRD-293 §4.2 — what each section draws until Wave 4 rebuilds it: today's tab, as it is. Where §4.2 sends a part
 * of an old tab elsewhere, the part is drawn there:
 * - Orchestrator is Auto; Appearance is two sections, Theme (choosing one, for everyone) and Themes (installing,
 *   updating, the default);
 * - Pause suggestions, the person's own, is on Notifications (US-113);
 * - the System Settings sub-tabs are Platform sections, or an operator's card "For the whole install": Models'
 *   is drawn by the page beside the body (./install-bodies.tsx), never inside its read-only part; Voice, Socials
 *   and Modules each draw their own; the Audit Logs sub-tab is a link from Credentials to Command Center ›
 *   Governance (D17); Automatos Cloud is Cloud sync; the version line is About, and Profile shows it too.
 */
import type { ComponentType, ReactNode } from 'react'

import { CredentialsTab } from '@/components/settings/CredentialsTab'
import { ModelsTab } from '@/components/settings/models/models-tab'
import { ProactiveAutoSection } from '@/components/settings/proactive-auto/proactive-auto-section'
import { AboutSection } from '@/components/settings/sections/about/about-section'
import { ApiKeysHeadAction } from '@/components/settings/sections/api-keys/api-keys-head-action'
import { ApiKeysSection } from '@/components/settings/sections/api-keys/api-keys-section'
import { BillingSection } from '@/components/settings/sections/billing/billing-section'
import { BlockedActionsSection } from '@/components/settings/sections/blocked-actions/blocked-actions-section'
import { ChannelsHeadAction } from '@/components/settings/sections/channels/channels-head-action'
import { ChannelsSection } from '@/components/settings/sections/channels/channels-section'
import { CloudSyncSection } from '@/components/settings/sections/cloud-sync/cloud-sync-section'
import { IconsSection } from '@/components/settings/sections/icons/icons-section'
import { ModulesSection } from '@/components/settings/sections/modules/modules-section'
import { NotificationsSection } from '@/components/settings/sections/notifications/notifications-section'
import { PhonesDevicesSection } from '@/components/settings/sections/phones-devices/phones-devices-section'
import { ProfileSection } from '@/components/settings/sections/profile/profile-section'
import { SessionModeSection } from '@/components/settings/sections/session-mode/session-mode-section'
import { SocialsSection } from '@/components/settings/sections/socials/socials-section'
import { ThemeSection } from '@/components/settings/sections/theme/theme-section'
import { ThemesSection } from '@/components/settings/sections/themes/themes-section'
import { VoiceSection } from '@/components/settings/sections/voice/voice-section'
import { WebhooksSection } from '@/components/settings/sections/webhooks/webhooks-section'
import { WidgetSection } from '@/components/settings/sections/widget/widget-section'
import SystemLLMSettingsTab from '@/components/settings/SystemLLMSettingsTab'
import { SystemPromptsTab } from '@/components/settings/SystemPromptsTab'
import { WhatAutoDependsOn } from '@/components/settings/what-auto-depends-on'
import type { SettingsSectionId } from '@/lib/settings/sections'

import { AuditLogLink } from './audit-log-link'
import { LimitsBody, LoggingBody } from './install-bodies'

export interface SectionBodyProps {
  /** The install's operator (whose card "For the whole install" the page draws beside the body). */
  readonly isOperator: boolean
  /** The person may read this section and change nothing (D29). A rebuilt section draws its own rows read-only. */
  readonly readOnly: boolean
}

const STACK = 'space-y-6'

function AutoBody() {
  return (
    <div className={STACK}>
      <WhatAutoDependsOn />
      <ProactiveAutoSection />
      <SystemLLMSettingsTab />
    </div>
  )
}

/** A reader is not taken into a model's details by a `?model=` link: they can open none from the list either. */
function ModelsBody({ readOnly }: SectionBodyProps) {
  return <ModelsTab readOnly={readOnly} />
}

/** D17: the credential audit sub-tab is gone; the workspace's one audit log is in Command Center › Governance. */
function CredentialsBody() {
  return (
    <div className={STACK}>
      <CredentialsTab />
      <AuditLogLink />
    </div>
  )
}

const BODIES: Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>> = {
  profile: ProfileSection,
  notifications: NotificationsSection,
  'phones-devices': PhonesDevicesSection,
  theme: ThemeSection,
  auto: AutoBody,
  models: ModelsBody,
  modules: ModulesSection,
  themes: ThemesSection,
  billing: BillingSection,
  channels: ChannelsSection,
  credentials: CredentialsBody,
  voice: VoiceSection,
  socials: SocialsSection,
  'api-keys': ApiKeysSection,
  webhooks: WebhooksSection,
  widget: WidgetSection,
  prompts: SystemPromptsTab,
  limits: LimitsBody,
  logging: LoggingBody,
  'blocked-actions': BlockedActionsSection,
  icons: IconsSection,
  'session-mode': SessionModeSection,
  'cloud-sync': CloudSyncSection,
  about: AboutSection,
}

/**
 * The sections rebuilt on the Settings parts (Wave 4). Each draws its own read-only state, row by row, so the
 * shell shows the read-only line above it and does not disable the whole body.
 */
export const REBUILT_SECTIONS: ReadonlySet<SettingsSectionId> = new Set<SettingsSectionId>([
  'profile', 'notifications', 'phones-devices', 'theme', 'modules', 'themes', 'billing', 'channels', 'voice',
  'socials', 'api-keys', 'webhooks', 'widget', 'blocked-actions', 'icons', 'session-mode', 'cloud-sync', 'about',
])

/** A section's one action at the right of its head, where it has one. */
const HEAD_ACTIONS: Partial<Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>>> = {
  channels: ChannelsHeadAction,
  'api-keys': ApiKeysHeadAction,
}

type OpenSectionProps = SectionBodyProps & { readonly id: SettingsSectionId }

export function SectionBody({ id, isOperator, readOnly }: OpenSectionProps) {
  const Body = BODIES[id]
  return <Body isOperator={isOperator} readOnly={readOnly} />
}

/** The open section's head action, or null when it has none. */
export function sectionHeadAction({ id, isOperator, readOnly }: OpenSectionProps): ReactNode {
  const Action = HEAD_ACTIONS[id]
  return Action ? <Action isOperator={isOperator} readOnly={readOnly} /> : null
}
