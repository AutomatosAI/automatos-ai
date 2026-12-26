import React from 'react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const { requestMock, useWorkspaceMock, isManagerMock } = vi.hoisted(() => ({
  requestMock: vi.fn(),
  useWorkspaceMock: vi.fn(),
  isManagerMock: vi.fn(),
}))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: requestMock, post: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => useWorkspaceMock(),
  useWorkspaceOptional: () => useWorkspaceMock(),
}))
vi.mock('@/components/shared/page/use-workspace-manager', () => ({
  useIsWorkspaceManager: () => isManagerMock(),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: Record<string, unknown>) => (
    <a href={href as string} {...(rest as Record<string, string>)}>
      {children as React.ReactNode}
    </a>
  ),
}))

import { WorkspaceSwitcher } from '@/components/layout/workspace-switcher'
import { LowCreditsBanner } from '@/components/onboarding/low-credits-banner'
import { TrialExhaustedBanner } from '@/components/onboarding/trial-exhausted-banner'
import {
  DELIVERABLE_CARD_PART,
  deliverableCardsOfMessage,
  liveTurnPartsFromToolData,
  turnPartsOf,
} from '@/lib/chat/turn-parts'
import type { BillingSummary } from '@/hooks/use-billing-summary'
import type { ChatMessage } from '@/types'

const LOW_SUMMARY: BillingSummary = {
  plan: 'pro',
  plan_name: 'Pro',
  price_usd: 29,
  price_label: 'monthly',
  billing_open: true,
  status: 'active',
  renewal_date: null,
  balance: { trial: 50, monthly: 0, topup: 0, spendable: 50 },
  trial_credits: 500,
  platform_ai: true,
  metered: true,
  paused: false,
  low: true,
  own_keys: false,
}

function withQuery(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

describe('PRD-304 Wave 1 — WorkspaceSwitcher, Upgrade-first banner, LowCreditsBanner & deliverable_card@1', () => {
  beforeEach(() => {
    requestMock.mockReset()
    useWorkspaceMock.mockReset()
    isManagerMock.mockReset()
    localStorage.clear()
  })

  it('WorkspaceSwitcher opens dropdown for 2+ workspaces and switches active workspace', async () => {
    const switchWorkspace = vi.fn().mockResolvedValue(undefined)
    useWorkspaceMock.mockReturnValue({
      workspace: { id: 'ws-1', name: 'Personal', role: 'owner' },
      refreshWorkspace: vi.fn(),
      switchWorkspace,
    })
    requestMock.mockResolvedValue({
      workspaces: [
        { id: 'ws-1', name: 'Personal', role: 'owner', is_personal: true, current: true },
        { id: 'ws-2', name: 'Acme Team', role: 'editor', is_personal: false, current: false },
      ],
    })

    withQuery(<WorkspaceSwitcher workspaceName="Personal" workspaceMark="P" collapsed={false} />)
    const trigger = await screen.findByTestId('workspace-switcher-trigger')
    fireEvent.click(trigger)
    const option = await screen.findByTestId('workspace-option-ws-2')
    fireEvent.click(option)

    await waitFor(() => {
      expect(switchWorkspace).toHaveBeenCalledWith('ws-2')
    })
  })

  it('TrialExhaustedBanner leads with Upgrade to Pro for managers and prompts explicit non-managers to contact admin', async () => {
    useWorkspaceMock.mockReturnValue({
      workspace: { role: 'owner', onboarding: { stage: 'completed' } },
      refreshWorkspace: vi.fn(),
    })
    requestMock.mockResolvedValue({ ...LOW_SUMMARY, paused: true, status: 'paused' })

    const mgr = withQuery(<TrialExhaustedBanner />)
    const cta = await screen.findByTestId('trial-exhausted-top-up')
    expect(cta).toHaveTextContent('Upgrade to Pro')
    expect(cta).toHaveAttribute('href', '/settings/billing')
    expect(screen.getByTestId('trial-exhausted-byok-disclosure')).toHaveTextContent('Or bring your own API key')
    mgr.unmount()

    useWorkspaceMock.mockReturnValue({
      workspace: { role: 'viewer', onboarding: { stage: 'completed' } },
      refreshWorkspace: vi.fn(),
    })
    const viewer = withQuery(<TrialExhaustedBanner />)
    expect(await screen.findByTestId('trial-exhausted-admin-note')).toHaveTextContent('Ask your workspace admin')
    expect(screen.queryByTestId('trial-exhausted-top-up')).toBeNull()
    expect(screen.queryByTestId('trial-exhausted-byok-disclosure')).toBeNull()
    viewer.unmount()

    // Fail-open while workspace role has not resolved yet (matching WorkspaceProvider.canEdit).
    useWorkspaceMock.mockReturnValue({ workspace: null, refreshWorkspace: vi.fn() })
    withQuery(<TrialExhaustedBanner />)
    expect(await screen.findByTestId('trial-exhausted-top-up')).toHaveTextContent('Upgrade to Pro')
  })

  it('LowCreditsBanner links managers, prompts non-managers, hides for own_keys, and can be dismissed', async () => {
    requestMock.mockResolvedValue(LOW_SUMMARY)
    isManagerMock.mockReturnValue(true)

    const mgr = withQuery(<LowCreditsBanner />)
    expect(await screen.findByTestId('low-credits-banner')).toBeInTheDocument()
    expect(screen.getByTestId('low-credits-billing-link')).toHaveAttribute('href', '/settings/billing')
    fireEvent.click(screen.getByTestId('low-credits-dismiss'))
    expect(screen.queryByTestId('low-credits-banner')).toBeNull()
    mgr.unmount()

    isManagerMock.mockReturnValue(false)
    const viewer = withQuery(<LowCreditsBanner />)
    const viewerBanner = await screen.findByTestId('low-credits-banner')
    expect(viewerBanner).toHaveTextContent('ask your workspace admin')
    expect(screen.queryByTestId('low-credits-billing-link')).toBeNull()
    viewer.unmount()

    // BYOK workspaces (own_keys: true) must never see the low-credits warning.
    requestMock.mockResolvedValue({ ...LOW_SUMMARY, own_keys: true })
    isManagerMock.mockReturnValue(true)
    const byok = withQuery(<LowCreditsBanner />)
    await waitFor(() => expect(requestMock).toHaveBeenCalledTimes(3))
    expect(screen.queryByTestId('low-credits-banner')).toBeNull()
    byok.unmount()
  })

  it('LowCreditsBanner gives its place to what comes after it once it is dismissed (PRD-315 5.6)', async () => {
    useWorkspaceMock.mockReturnValue({ workspace: { id: 'ws-low', onboarding: { stage: 'completed' } } })
    isManagerMock.mockReturnValue(true)
    requestMock.mockResolvedValue(LOW_SUMMARY)
    withQuery(<LowCreditsBanner otherwise={<p>The next card</p>} />)
    const dismiss = await screen.findByTestId('low-credits-dismiss')
    expect(screen.queryByText('The next card')).toBeNull()
    fireEvent.click(dismiss)
    expect(screen.queryByTestId('low-credits-banner')).toBeNull()
    expect(screen.getByText('The next card')).toBeInTheDocument()
  })

  it('deliverable_card@1 parses from saved Message.parts and live turn_parts tool-data', () => {
    const part = { type: DELIVERABLE_CARD_PART, deliverable_id: 'deliv_42', title: 'Launch Deck', kind: 'document' }
    expect(turnPartsOf([part, part, { type: DELIVERABLE_CARD_PART, deliverable_id: '../bad' }]).deliverableCards).toEqual([
      { id: 'deliv_42', title: 'Launch Deck', kind: 'document' },
    ])
    expect(liveTurnPartsFromToolData({ type: 'tool-data', data: { turn_parts: [part] } })).toEqual({
      deliverableCards: [{ id: 'deliv_42', title: 'Launch Deck', kind: 'document' }],
    })
    const saved = { id: 'm1', role: 'assistant', content: 'Done', parts: [part] } as unknown as ChatMessage
    expect(deliverableCardsOfMessage(saved)).toEqual([{ id: 'deliv_42', title: 'Launch Deck', kind: 'document' }])
  })
})
