/**
 * PRD-293 §4.2, Wave 4 — which component each Settings section draws (US-404, US-405, US-407, US-410): Credentials,
 * Auto, Models, Limits, Logging and Prompts draw their rebuilt sections, each given whether the person is the operator and
 * whether they only read, which each draws itself (the shell wraps no section in a read-only part); Credentials
 * has its head action, the others none. The page test stands in for this file's module, so the mapping is tested
 * here. Every section module is a stand-in: each has its own tests. That a section loads only when it is opened is
 * section-loads-when-opened.test.tsx's.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

interface StubProps {
  readonly isOperator: boolean
  readonly readOnly: boolean
}

vi.mock('next/dynamic', async () => ({ default: (await import('./dynamic-double')).dynamicDouble }))
vi.mock('@/components/settings/sections/about/about-section', () => ({ AboutSection: () => null }))
vi.mock('@/components/settings/sections/api-keys/api-keys-head-action', () => ({ ApiKeysHeadAction: () => null }))
vi.mock('@/components/settings/sections/api-keys/api-keys-section', () => ({ ApiKeysSection: () => null }))
vi.mock('@/components/settings/sections/appearance/appearance-section', () => ({
  AppearanceSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-appearance" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/appearance/workspace-appearance-section', () => ({
  WorkspaceAppearanceSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-workspace-appearance" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/auto/auto-section', () => ({
  AutoSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-auto" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/billing/billing-section', () => ({ BillingSection: () => null }))
vi.mock('@/components/settings/sections/blocked-actions/blocked-actions-section', () => ({ BlockedActionsSection: () => null }))
vi.mock('@/components/settings/sections/channels/channels-head-action', () => ({ ChannelsHeadAction: () => null }))
vi.mock('@/components/settings/sections/channels/channels-section', () => ({ ChannelsSection: () => null }))
vi.mock('@/components/settings/sections/cloud-sync/cloud-sync-section', () => ({ CloudSyncSection: () => null }))
vi.mock('@/components/settings/sections/credential-store/credential-store-head-action', () => ({
  CredentialStoreHeadAction: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-credentials-head-action" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/credential-store/credential-store-section', () => ({
  CredentialStoreSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-credentials" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/icons/icons-section', () => ({ IconsSection: () => null }))
vi.mock('@/components/settings/sections/limits/limits-section', () => ({
  LimitsSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-limits" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/logging/logging-section', () => ({
  LoggingSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-logging" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/models/models-section', () => ({
  ModelsSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-models" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/modules/modules-section', () => ({ ModulesSection: () => null }))
vi.mock('@/components/settings/sections/move-workspace/move-workspace-section', () => ({ MoveWorkspaceSection: () => null }))
vi.mock('@/components/settings/sections/notifications/notifications-section', () => ({ NotificationsSection: () => null }))
vi.mock('@/components/settings/sections/phones-devices/phones-devices-section', () => ({ PhonesDevicesSection: () => null }))
vi.mock('@/components/settings/sections/profile/profile-section', () => ({ ProfileSection: () => null }))
vi.mock('@/components/settings/sections/prompts/prompts-section', () => ({
  PromptsSection: ({ isOperator, readOnly }: StubProps) => (
    <div data-testid="drawn-prompts" data-operator={String(isOperator)} data-read-only={String(readOnly)} />
  ),
}))
vi.mock('@/components/settings/sections/session-mode/session-mode-section', () => ({ SessionModeSection: () => null }))
vi.mock('@/components/settings/sections/socials/socials-section', () => ({ SocialsSection: () => null }))
vi.mock('@/components/settings/sections/voice/voice-section', () => ({ VoiceSection: () => null }))
vi.mock('@/components/settings/sections/webhooks/webhooks-section', () => ({ WebhooksSection: () => null }))
vi.mock('@/components/settings/sections/widget/widget-section', () => ({ WidgetSection: () => null }))

import type { SettingsSectionId } from '@/lib/settings/sections'

import { SectionBody, sectionHeadAction } from '../section-bodies'

const JOINED: readonly (readonly [SettingsSectionId, string])[] = [
  ['credentials', 'drawn-credentials'],
  ['auto', 'drawn-auto'],
  ['models', 'drawn-models'],
  ['limits', 'drawn-limits'],
  ['logging', 'drawn-logging'],
  ['prompts', 'drawn-prompts'],
  ['appearance', 'drawn-appearance'],
  ['workspace-appearance', 'drawn-workspace-appearance'],
]

afterEach(cleanup)

describe('the rebuilt sections joined in round 2', () => {
  it.each(JOINED)('%s draws its rebuilt section, with the person’s facts', async (id, testId) => {
    render(<SectionBody id={id} isOperator readOnly={false} />)

    const drawn = await screen.findByTestId(testId)
    expect(drawn).toHaveAttribute('data-operator', 'true')
    expect(drawn).toHaveAttribute('data-read-only', 'false')
  })

  it.each(JOINED)('%s is passed a reader’s read-only', async (id, testId) => {
    render(<SectionBody id={id} isOperator={false} readOnly />)

    expect(await screen.findByTestId(testId)).toHaveAttribute('data-read-only', 'true')
  })

  it('Credentials has its head action; Auto, Models, Limits, Logging and Prompts have none', async () => {
    render(<>{sectionHeadAction({ id: 'credentials', isOperator: false, readOnly: false })}</>)
    expect(await screen.findByTestId('drawn-credentials-head-action')).toHaveAttribute('data-read-only', 'false')

    for (const id of ['auto', 'models', 'limits', 'logging', 'prompts'] as const) {
      expect(sectionHeadAction({ id, isOperator: true, readOnly: false })).toBeNull()
    }
  })
})
