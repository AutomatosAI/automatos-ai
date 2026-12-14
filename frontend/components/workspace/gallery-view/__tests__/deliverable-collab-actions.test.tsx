import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'

const nav = vi.hoisted(() => ({ push: vi.fn() }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push }),
}))

const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
vi.mock('sonner', () => ({ toast: toastMock }))

const wsMock = vi.hoisted(() => ({ canEdit: true }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ canEdit: wsMock.canEdit }),
}))

import { DeliverableCollabActions } from '../deliverable-collab-actions'
import { ChannelListRow } from '@/components/settings/sections/channels/channel-list-row'

const SAMPLE_DELIVERABLE = {
  id: 'deliv-123',
  title: 'Q4 Market Brief',
  artifact_type: 'document',
} as any

describe('PRD-304 Wave 2 — DeliverableCollabActions & Discord outbound badge', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    wsMock.canEdit = true
    Object.assign(navigator, {
      clipboard: { writeText: vi.fn().mockResolvedValue(undefined) },
    })
  })

  afterEach(cleanup)

  it('copies a workspace-scoped permalink on Share and routes to Mission planning on Fork', async () => {
    render(<DeliverableCollabActions deliverable={SAMPLE_DELIVERABLE} />)

    fireEvent.click(screen.getByTestId('deliverable-share-btn'))
    await waitFor(() =>
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
        `${window.location.origin}/deliverables?deliverable=deliv-123`,
      ),
    )
    expect(toastMock.success).toHaveBeenCalledWith('Workspace link copied')

    fireEvent.click(screen.getByTestId('deliverable-fork-mission-btn'))
    expect(nav.push).toHaveBeenCalledWith('/chat?mode=plan&from=deliverable&deliverableId=deliv-123')
  })

  it('hides Fork to Mission for viewers while keeping Share available', () => {
    wsMock.canEdit = false
    render(<DeliverableCollabActions deliverable={SAMPLE_DELIVERABLE} />)
    expect(screen.getByTestId('deliverable-share-btn')).toBeInTheDocument()
    expect(screen.queryByTestId('deliverable-fork-mission-btn')).toBeNull()
  })

  it('renders an Outbound notifications only badge on Discord rows (available & connected) and not on Slack', () => {
    const { rerender } = render(
      <ul>
        <ChannelListRow openId="discord" name="Discord" state={<span>Not connected</span>} testId="row-discord" />
      </ul>,
    )
    expect(screen.getByTestId('channel-outbound-only-badge')).toHaveTextContent('Outbound notifications only')

    rerender(
      <ul>
        <ChannelListRow
          openId="00000000-0000-0000-0000-000000000001"
          platformId="discord"
          name="Discord"
          state={<span>Connected</span>}
          testId="row-discord-connected"
        />
      </ul>,
    )
    expect(screen.getByTestId('channel-outbound-only-badge')).toHaveTextContent('Outbound notifications only')

    rerender(
      <ul>
        <ChannelListRow openId="slack" platformId="slack" name="Slack" state={<span>Connected</span>} testId="row-slack" />
      </ul>,
    )
    expect(screen.queryByTestId('channel-outbound-only-badge')).toBeNull()
  })
})
