'use client'

/**
 * PRD-293 §4.2 — what each section draws until Wave 4 rebuilds it: today's tab, as it is. Where §4.2 sends a part
 * of an old tab elsewhere, the part is drawn there:
 * - Orchestrator is Auto; Appearance is two sections, Theme (choosing one, for everyone) and Themes (installing,
 *   updating, the default: the whole of today's tab, whose controls follow the role);
 * - Pause suggestions, the person's own, is on Notifications too (US-113 takes it off Auto);
 * - the System Settings sub-tabs are Platform sections, or an operator's card "For the whole install" on Models,
 *   Voice and Socials (./install-bodies.tsx); Automatos Cloud is Cloud sync; the version line is About.
 */
import type { ComponentType, ReactNode } from 'react'

import ProfileSection from '@/app/settings/profile/profile-section'
import { InstallVersion } from '@/app/settings/profile/install-version'
import { ApiKeyManager } from '@/components/settings/ApiKeyManager'
import { AutomatosCloudPanel } from '@/components/settings/automatos-cloud-panel'
import { BillingTab } from '@/components/settings/billing/billing-tab'
import { ChannelsSettingsTab } from '@/components/settings/ChannelsSettingsTab'
import { CredentialsTab } from '@/components/settings/CredentialsTab'
import { ModelsTab } from '@/components/settings/models/models-tab'
import { ModulesTab } from '@/components/settings/modules/modules-tab'
import { NotificationsSettingsTab } from '@/components/settings/NotificationsSettingsTab'
import { PhonesDevicesTab } from '@/components/settings/phones-devices/phones-devices-tab'
import { PauseSuggestionsRow } from '@/components/settings/proactive-auto/pause-row'
import { ProactiveAutoSection } from '@/components/settings/proactive-auto/proactive-auto-section'
import { SessionModeTab } from '@/components/settings/SessionModeTab'
import { SystemIconsSettingsTab } from '@/components/settings/SystemIconsSettingsTab'
import SystemLLMSettingsTab from '@/components/settings/SystemLLMSettingsTab'
import { SystemPromptsTab } from '@/components/settings/SystemPromptsTab'
import { AppearanceTab } from '@/components/settings/themes/appearance-tab'
import { InstalledList } from '@/components/settings/themes/installed-list'
import WebhooksSettingsTab from '@/components/settings/WebhooksSettingsTab'
import { WhatAutoDependsOn } from '@/components/settings/what-auto-depends-on'
import { WidgetSdkTab } from '@/components/settings/WidgetSdkTab'
import { WorkspaceSocialsCard } from '@/components/settings/WorkspaceSocialsCard'
import { WorkspaceVoiceLiveCard } from '@/components/settings/WorkspaceVoiceLiveCard'
import { Card, CardContent } from '@/components/ui/card'
import type { SettingsSectionId } from '@/lib/settings/sections'

import {
  BlockedActionsBody, LimitsBody, LoggingBody, ModelsInstallCard, SocialsInstallCard, VoiceInstallCard,
} from './install-bodies'

export interface SectionBodyProps {
  /** The install's operator, who also gets the section's card "For the whole install". */
  readonly isOperator: boolean
  /** The person may read this section and change nothing (D29). A rebuilt section draws its own rows read-only. */
  readonly readOnly: boolean
}

const STACK = 'space-y-6'

function NotificationsBody() {
  return (
    <div className={STACK}>
      <NotificationsSettingsTab />
      <Card>
        <CardContent className="pt-6">
          <PauseSuggestionsRow />
        </CardContent>
      </Card>
    </div>
  )
}

function ThemeBody() {
  return (
    <Card>
      <CardContent className="pt-6">
        <InstalledList canManage={false} />
      </CardContent>
    </Card>
  )
}

function AutoBody() {
  return (
    <div className={STACK}>
      <WhatAutoDependsOn />
      <ProactiveAutoSection />
      <SystemLLMSettingsTab />
    </div>
  )
}

function ModelsBody({ isOperator }: SectionBodyProps) {
  return (
    <div className={STACK}>
      <ModelsTab />
      {isOperator && <ModelsInstallCard />}
    </div>
  )
}

function VoiceBody({ isOperator }: SectionBodyProps) {
  return (
    <div className={STACK}>
      <WorkspaceVoiceLiveCard />
      {isOperator && <VoiceInstallCard />}
    </div>
  )
}

function SocialsBody({ isOperator }: SectionBodyProps) {
  return (
    <div className={STACK}>
      <WorkspaceSocialsCard />
      {isOperator && <SocialsInstallCard />}
    </div>
  )
}

function ModulesBody({ isOperator }: SectionBodyProps) {
  return <ModulesTab isSystemAdmin={isOperator} />
}

function AboutBody() {
  return (
    <Card>
      <CardContent className="pt-3">
        <InstallVersion />
      </CardContent>
    </Card>
  )
}

const BODIES: Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>> = {
  profile: ProfileSection,
  notifications: NotificationsBody,
  'phones-devices': PhonesDevicesTab,
  theme: ThemeBody,
  auto: AutoBody,
  models: ModelsBody,
  modules: ModulesBody,
  themes: AppearanceTab,
  billing: BillingTab,
  channels: ChannelsSettingsTab,
  credentials: CredentialsTab,
  voice: VoiceBody,
  socials: SocialsBody,
  'api-keys': ApiKeyManager,
  webhooks: WebhooksSettingsTab,
  widget: WidgetSdkTab,
  prompts: SystemPromptsTab,
  limits: LimitsBody,
  logging: LoggingBody,
  'blocked-actions': BlockedActionsBody,
  icons: SystemIconsSettingsTab,
  'session-mode': SessionModeTab,
  'cloud-sync': AutomatosCloudPanel,
  about: AboutBody,
}

/**
 * The sections rebuilt on the Settings parts (Wave 4). Each draws its own read-only state, row by row, so the
 * shell shows the read-only line above it and does not disable the whole body.
 */
export const REBUILT_SECTIONS: ReadonlySet<SettingsSectionId> = new Set<SettingsSectionId>([])

/** A section's one action at the right of its head, where it has one. */
const HEAD_ACTIONS: Partial<Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>>> = {}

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
