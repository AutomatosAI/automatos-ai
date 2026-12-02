/**
 * PRD-222 US-019 — the chat-surface mount for inline connect cards.
 *
 * PRD-286 W2 (US-202): the cards read `needs_connecting` of `GET /api/tools/connected`
 * (the apps the workspace's agents need that are not connected), through the same hook
 * the Tools page reads it with. The `added` / `pending` connection rows they used to
 * read no longer exist. Off the build stage, or with nothing needed, it renders
 * nothing. ConnectAppCard is stubbed — the card's own OAuth/callback behaviour is
 * covered by connect-app-card.test.tsx.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen } from '@testing-library/react'

const { useWorkspaceMock, useWorkspaceAppsMock } = vi.hoisted(() => ({
  useWorkspaceMock: vi.fn(),
  useWorkspaceAppsMock: vi.fn(),
}))

vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => useWorkspaceMock() }))
vi.mock('@/hooks/use-tools-api', () => ({
  useWorkspaceApps: (opts?: { enabled?: boolean }) => useWorkspaceAppsMock(opts),
}))
vi.mock('../connect-app-card', () => ({
  ConnectAppCard: ({ appName, displayName, expired }: { appName: string; displayName?: string; expired?: boolean }) => (
    <div
      data-testid="stub-connect-card"
      data-app={appName.toUpperCase()}
      data-label={displayName ?? ''}
      data-expired={expired ? 'true' : 'false'}
    />
  ),
}))

import { OnboardingConnectCards } from '../onboarding-connect-cards'

interface Needed {
  app_name: string
  display_name?: string
  reason?: string
}

function setup(stage: string | undefined, needed: Needed[], apps: Array<{ app_name: string; status: string }> = []) {
  useWorkspaceMock.mockReturnValue({ workspace: stage ? { onboarding: { stage } } : {} })
  useWorkspaceAppsMock.mockReturnValue({ data: { apps, total: apps.length, needs_connecting: needed } })
}

describe('OnboardingConnectCards (US-019, PRD-286 US-202)', () => {
  beforeEach(() => {
    useWorkspaceMock.mockReset()
    useWorkspaceAppsMock.mockReset()
  })

  it('renders nothing outside the build stage, and does not read the apps', () => {
    setup('powerup', [{ app_name: 'GMAIL' }])
    const { container } = render(<OnboardingConnectCards />)
    expect(container).toBeEmptyDOMElement()
    expect(useWorkspaceAppsMock).toHaveBeenCalledWith({ enabled: false })
  })

  it('surfaces a connect card for each app the agents need during building', () => {
    setup(
      'building',
      [{ app_name: 'GMAIL', display_name: 'Gmail' }, { app_name: 'SLACK', display_name: 'Slack' }],
      [{ app_name: 'NOTION', status: 'active' }], // connected — not offered
    )
    render(<OnboardingConnectCards />)
    const cards = screen.getAllByTestId('stub-connect-card')
    expect(cards.map((c) => c.getAttribute('data-app'))).toEqual(['GMAIL', 'SLACK'])
    expect(cards.map((c) => c.getAttribute('data-label'))).toEqual(['Gmail', 'Slack'])
    expect(useWorkspaceAppsMock).toHaveBeenCalledWith({ enabled: true })
  })

  it('PRD-286 W5: tells the card an app whose sign-in expired; an app agents need, or one with no reason, is not', () => {
    setup('building', [
      { app_name: 'GMAIL', reason: 'expired' },
      { app_name: 'SLACK', reason: 'agents' },
      { app_name: 'NOTION' },
    ])
    render(<OnboardingConnectCards />)
    const cards = screen.getAllByTestId('stub-connect-card')
    expect(cards.map((c) => c.getAttribute('data-app'))).toEqual(['GMAIL', 'SLACK', 'NOTION'])
    expect(cards.map((c) => c.getAttribute('data-expired'))).toEqual(['true', 'false', 'false'])
  })

  it('offers each needed app once', () => {
    setup('building', [{ app_name: 'GMAIL' }, { app_name: 'gmail' }])
    render(<OnboardingConnectCards />)
    expect(screen.getAllByTestId('stub-connect-card')).toHaveLength(1)
  })

  it('renders nothing when no app needs connecting', () => {
    setup('building', [], [{ app_name: 'GMAIL', status: 'active' }])
    const { container } = render(<OnboardingConnectCards />)
    expect(container).toBeEmptyDOMElement()
  })

  it('applies the caller-supplied positioning className', () => {
    setup('building', [{ app_name: 'GMAIL' }])
    render(<OnboardingConnectCards className="fixed bottom-28" />)
    expect(screen.getByTestId('onboarding-connect-cards').className).toContain('fixed bottom-28')
  })
})
