'use client'

/**
 * PRD-293 §4.2, Wave 4 — what each Settings section draws: one component per section, from its own folder
 * (sections/<name>/), rebuilt on the Settings parts, except Prompts, which is still today's tab. Each rebuilt
 * section draws its own read-only rows and, for the operator, its own cards "For the whole install", never inside
 * a read-only part. Where §4.2 sends a part of an old tab elsewhere, it is drawn there: Orchestrator is Auto;
 * Pause suggestions, the person's own, is on Notifications (US-113); the System Settings sub-tabs are Platform
 * sections; the audit log is a link from Credentials to Command Center › Governance (D17); Automatos Cloud is
 * Cloud sync; the version line is About, and Profile shows it too.
 */
import type { ComponentType, ReactNode } from 'react'

import { AboutSection } from '@/components/settings/sections/about/about-section'
import { ApiKeysHeadAction } from '@/components/settings/sections/api-keys/api-keys-head-action'
import { ApiKeysSection } from '@/components/settings/sections/api-keys/api-keys-section'
import { AutoSection } from '@/components/settings/sections/auto/auto-section'
import { BillingSection } from '@/components/settings/sections/billing/billing-section'
import { BlockedActionsSection } from '@/components/settings/sections/blocked-actions/blocked-actions-section'
import { ChannelsHeadAction } from '@/components/settings/sections/channels/channels-head-action'
import { ChannelsSection } from '@/components/settings/sections/channels/channels-section'
import { CloudSyncSection } from '@/components/settings/sections/cloud-sync/cloud-sync-section'
import { CredentialStoreHeadAction } from '@/components/settings/sections/credential-store/credential-store-head-action'
import { CredentialStoreSection } from '@/components/settings/sections/credential-store/credential-store-section'
import { IconsSection } from '@/components/settings/sections/icons/icons-section'
import { LimitsSection } from '@/components/settings/sections/limits/limits-section'
import { LoggingSection } from '@/components/settings/sections/logging/logging-section'
import { ModelsSection } from '@/components/settings/sections/models/models-section'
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
import { SystemPromptsTab } from '@/components/settings/SystemPromptsTab'
import type { SettingsSectionId } from '@/lib/settings/sections'

export interface SectionBodyProps {
  /** The install's operator, who also gets the section's cards "For the whole install". */
  readonly isOperator: boolean
  /** The person may read this section and change nothing (D29). A rebuilt section draws its own rows read-only. */
  readonly readOnly: boolean
}

const BODIES: Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>> = {
  profile: ProfileSection,
  notifications: NotificationsSection,
  'phones-devices': PhonesDevicesSection,
  theme: ThemeSection,
  auto: AutoSection,
  models: ModelsSection,
  modules: ModulesSection,
  themes: ThemesSection,
  billing: BillingSection,
  channels: ChannelsSection,
  credentials: CredentialStoreSection,
  voice: VoiceSection,
  socials: SocialsSection,
  'api-keys': ApiKeysSection,
  webhooks: WebhooksSection,
  widget: WidgetSection,
  prompts: SystemPromptsTab,
  limits: LimitsSection,
  logging: LoggingSection,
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
  'profile', 'notifications', 'phones-devices', 'theme', 'auto', 'models', 'modules', 'themes', 'billing',
  'channels', 'credentials', 'voice', 'socials', 'api-keys', 'webhooks', 'widget', 'limits', 'logging',
  'blocked-actions', 'icons', 'session-mode', 'cloud-sync', 'about',
])

/** A section's one action at the right of its head, where it has one. */
const HEAD_ACTIONS: Partial<Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>>> = {
  channels: ChannelsHeadAction,
  credentials: CredentialStoreHeadAction,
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
