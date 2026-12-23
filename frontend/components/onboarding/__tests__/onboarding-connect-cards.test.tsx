/**
 * PRD-222 US-019 — the chat-surface mount for inline connect cards.
 *
 * PRD-286 W2 (US-202): the cards read `needs_connecting` of `GET /api/tools/connected`
 * (the apps the workspace's agents need that are not connected), through the same hook
 * the Tools page reads it with. The `added` / `pending` connection rows they used to
 * read no longer exist. PRD-315 5.6: one app at a time, with the way to the next one.
 * Off the build stage, or with nothing needed, it renders what comes after it, or
 * nothing. ConnectAppCard is stubbed — the card's own OAuth/callback behaviour is
 * covered by connect-app-card.test.tsx.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'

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

/** The one card that shows, and the app it is for. */
const shownApp = () => screen.getByTestId('stub-connect-card').getAttribute('data-app')
const nextApp = () => fireEvent.click(screen.getByRole('button', { name: 'Next app' }))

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

  it('surfaces the apps the agents need during building, one card at a time', () => {
    setup(
      'building',
      [{ app_name: 'GMAIL', display_name: 'Gmail' }, { app_name: 'SLACK', display_name: 'Slack' }],
      [{ app_name: 'NOTION', status: 'active' }], // connected — not offered
    )
    render(<OnboardingConnectCards />)
    expect(shownApp()).toBe('GMAIL')
    expect(screen.getByTestId('stub-connect-card')).toHaveAttribute('data-label', 'Gmail')
    expect(screen.getByText('App 1 of 2')).toBeInTheDocument()

    nextApp()
    expect(shownApp()).toBe('SLACK')
    expect(screen.getByTestId('stub-connect-card')).toHaveAttribute('data-label', 'Slack')
    expect(screen.getByText('App 2 of 2')).toBeInTheDocument()

    nextApp()
    expect(shownApp()).toBe('GMAIL')
    expect(useWorkspaceAppsMock).toHaveBeenCalledWith({ enabled: true })
  })

  it('PRD-286 W5: tells the card an app whose sign-in expired; an app agents need, or one with no reason, is not', () => {
    setup('building', [
      { app_name: 'GMAIL', reason: 'expired' },
      { app_name: 'SLACK', reason: 'agents' },
      { app_name: 'NOTION' },
    ])
    render(<OnboardingConnectCards />)
    const seen = [0, 1, 2].map(() => {
      const expired = screen.getByTestId('stub-connect-card').getAttribute('data-expired')
      const app = shownApp()
      nextApp()
      return [app, expired]
    })
    expect(seen).toEqual([['GMAIL', 'true'], ['SLACK', 'false'], ['NOTION', 'false']])
  })

  it('offers each needed app once', () => {
    setup('building', [{ app_name: 'GMAIL' }, { app_name: 'gmail' }])
    render(<OnboardingConnectCards />)
    expect(screen.getAllByTestId('stub-connect-card')).toHaveLength(1)
    expect(screen.queryByRole('button', { name: 'Next app' })).toBeNull()
  })

  it('renders nothing when no app needs connecting', () => {
    setup('building', [], [{ app_name: 'GMAIL', status: 'active' }])
    const { container } = render(<OnboardingConnectCards />)
    expect(container).toBeEmptyDOMElement()
  })

  it('draws what comes after it while no app needs connecting, and only then (PRD-315 5.6)', () => {
    setup('building', [])
    const { rerender } = render(<OnboardingConnectCards otherwise={<p>The next card</p>} />)
    expect(screen.getByText('The next card')).toBeInTheDocument()

    setup('building', [{ app_name: 'GMAIL' }])
    rerender(<OnboardingConnectCards otherwise={<p>The next card</p>} />)
    expect(shownApp()).toBe('GMAIL')
    expect(screen.queryByText('The next card')).toBeNull()
  })

  it('applies the caller-supplied positioning className', () => {
    setup('building', [{ app_name: 'GMAIL' }])
    render(<OnboardingConnectCards className="fixed bottom-28" />)
    expect(screen.getByTestId('onboarding-connect-cards').className).toContain('fixed bottom-28')
  })
})
