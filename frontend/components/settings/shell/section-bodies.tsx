'use client'

/**
 * PRD-293 §4.2, Wave 4 — what each Settings section draws: one component per section, from its own folder
 * (sections/<name>/), rebuilt on the Settings parts. Each
 * section draws its own read-only rows and, for the operator, its own cards "For the whole install", never inside
 * a read-only part. Where §4.2 sends a part of an old tab elsewhere, it is drawn there: Orchestrator is Auto;
 * Pause suggestions, the person's own, is on Notifications (US-113); the System Settings sub-tabs are Platform
 * sections; the audit log is a link from Credentials to Command Center › Governance (D17); Automatos Cloud is
 * Cloud sync; the version line is About, and Profile shows it too.
 *
 * Only one section is on screen, so each is its own download, fetched when it is opened: Billing's payment forms and
 * Appearance's look editor are not in every other section's page.
 */
import type { ComponentType, ReactNode } from 'react'
import dynamic from 'next/dynamic'

import { SECTION_COLUMNS } from '@/components/settings/parts/section-frame'
import { PageLoading } from '@/components/shared/page/load-states'
import { Skeleton } from '@/components/ui/skeleton'
import type { SettingsSectionId } from '@/lib/settings/sections'

export interface SectionBodyProps {
  /** The install's operator, who also gets the section's cards "For the whole install". */
  readonly isOperator: boolean
  /** The person may read this section and change nothing (D29). The section draws its own rows read-only. */
  readonly readOnly: boolean
}

/** While a section's code is on the way: the shape its own first read shows next (parts/section-frame.tsx). */
function SectionLoading() {
  return <PageLoading name="settings" columns={SECTION_COLUMNS} testId="section-loading" />
}

/** Holds a head action's place, so the words beside it do not wrap again when it arrives. */
function HeadActionLoading() {
  return <Skeleton className="h-[34px] w-[150px] rounded-lg" aria-hidden="true" />
}

const BODIES: Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>> = {
  profile: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/profile/profile-section').then((m) => m.ProfileSection),
    { loading: SectionLoading },
  ),
  notifications: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/notifications/notifications-section').then((m) => m.NotificationsSection),
    { loading: SectionLoading },
  ),
  'phones-devices': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/phones-devices/phones-devices-section').then((m) => m.PhonesDevicesSection),
    { loading: SectionLoading },
  ),
  appearance: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/appearance/appearance-section').then((m) => m.AppearanceSection),
    { loading: SectionLoading },
  ),
  auto: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/auto/auto-section').then((m) => m.AutoSection),
    { loading: SectionLoading },
  ),
  models: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/models/models-section').then((m) => m.ModelsSection),
    { loading: SectionLoading },
  ),
  modules: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/modules/modules-section').then((m) => m.ModulesSection),
    { loading: SectionLoading },
  ),
  'workspace-appearance': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/appearance/workspace-appearance-section').then((m) => m.WorkspaceAppearanceSection),
    { loading: SectionLoading },
  ),
  billing: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/billing/billing-section').then((m) => m.BillingSection),
    { loading: SectionLoading },
  ),
  'move-workspace': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/move-workspace/move-workspace-section').then((m) => m.MoveWorkspaceSection),
    { loading: SectionLoading },
  ),
  channels: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/channels/channels-section').then((m) => m.ChannelsSection),
    { loading: SectionLoading },
  ),
  credentials: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/credential-store/credential-store-section').then((m) => m.CredentialStoreSection),
    { loading: SectionLoading },
  ),
  voice: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/voice/voice-section').then((m) => m.VoiceSection),
    { loading: SectionLoading },
  ),
  socials: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/socials/socials-section').then((m) => m.SocialsSection),
    { loading: SectionLoading },
  ),
  'api-keys': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/api-keys/api-keys-section').then((m) => m.ApiKeysSection),
    { loading: SectionLoading },
  ),
  webhooks: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/webhooks/webhooks-section').then((m) => m.WebhooksSection),
    { loading: SectionLoading },
  ),
  widget: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/widget/widget-section').then((m) => m.WidgetSection),
    { loading: SectionLoading },
  ),
  prompts: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/prompts/prompts-section').then((m) => m.PromptsSection),
    { loading: SectionLoading },
  ),
  limits: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/limits/limits-section').then((m) => m.LimitsSection),
    { loading: SectionLoading },
  ),
  logging: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/logging/logging-section').then((m) => m.LoggingSection),
    { loading: SectionLoading },
  ),
  'blocked-actions': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/blocked-actions/blocked-actions-section').then((m) => m.BlockedActionsSection),
    { loading: SectionLoading },
  ),
  icons: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/icons/icons-section').then((m) => m.IconsSection),
    { loading: SectionLoading },
  ),
  'session-mode': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/session-mode/session-mode-section').then((m) => m.SessionModeSection),
    { loading: SectionLoading },
  ),
  'cloud-sync': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/cloud-sync/cloud-sync-section').then((m) => m.CloudSyncSection),
    { loading: SectionLoading },
  ),
  about: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/about/about-section').then((m) => m.AboutSection),
    { loading: SectionLoading },
  ),
}

/**
 * A section's one action at the right of its head, where it has one. Channels' shows nothing while it loads: it is
 * drawn only once the section's reads say a platform can still be connected. It still names a `loading`: without one
 * next/dynamic adds no Suspense boundary, and the whole section would wait for the button's code.
 */
const HEAD_ACTIONS: Partial<Readonly<Record<SettingsSectionId, ComponentType<SectionBodyProps>>>> = {
  channels: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/channels/channels-head-action').then((m) => m.ChannelsHeadAction),
    { loading: () => null },
  ),
  credentials: dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/credential-store/credential-store-head-action').then((m) => m.CredentialStoreHeadAction),
    { loading: HeadActionLoading },
  ),
  'api-keys': dynamic<SectionBodyProps>(
    () => import('@/components/settings/sections/api-keys/api-keys-head-action').then((m) => m.ApiKeysHeadAction),
    { loading: HeadActionLoading },
  ),
}

type OpenSectionProps = SectionBodyProps & { readonly id: SettingsSectionId }

export function SectionBody({ id, isOperator, readOnly }: OpenSectionProps) {
  const Body = BODIES[id]
  return <Body isOperator={isOperator} readOnly={readOnly} />
}

/** The open section's head action, or null when it has none. Every one changes something, so a reader has none. */
export function sectionHeadAction({ id, isOperator, readOnly }: OpenSectionProps): ReactNode {
  if (readOnly) return null
  const Action = HEAD_ACTIONS[id]
  return Action ? <Action isOperator={isOperator} readOnly={readOnly} /> : null
}
