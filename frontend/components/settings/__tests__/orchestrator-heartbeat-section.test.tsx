/**
 * PRD-293 US-106, US-107 (D19, D31) — the orchestrator heartbeat section.
 *
 * Its reports go where Notifications sends "Heartbeat complete": the section draws no
 * channel picker, one line says so and links to the Notifications settings. The last
 * result the history answered is drawn under Run Now.
 *
 * The collapsible renders its content so the fields are reachable without opening the
 * card, and the interval <Select> is a native <select> (Radix's listbox needs pointer
 * capture, which jsdom does not implement), as harness-settings-section.test.tsx does.
 */
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

type MockWrapperProps = { children: React.ReactNode }
type MockSelectProps = { value: string; onValueChange: (value: string) => void; children: React.ReactNode }
type MockSelectItemProps = { value: string; children: React.ReactNode }

vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: MockSelectProps) => (
    <select value={value} onChange={(e) => onValueChange(e.target.value)}>{children}</select>
  ),
  SelectTrigger: ({ children }: MockWrapperProps) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: MockWrapperProps) => <>{children}</>,
  SelectItem: ({ value, children }: MockSelectItemProps) => <option value={value}>{children}</option>,
}))
vi.mock('@/components/ui/help-tooltip', () => ({ InlineHelp: () => null }))
vi.mock('@/components/ui/collapsible', () => ({
  Collapsible: ({ children }: MockWrapperProps) => <>{children}</>,
  CollapsibleTrigger: ({ children }: MockWrapperProps) => <>{children}</>,
  CollapsibleContent: ({ children }: MockWrapperProps) => <>{children}</>,
}))

import { OrchestratorHeartbeatSection } from '../orchestrator-heartbeat-section'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'

const LAST = {
  id: 7, status: 'success', findings: [{ check: 'llm_analysis', detail: 'All agents healthy' }],
  actions_taken: [], tokens_used: 120, created_at: '2026-12-05T09:00:00',
}

function draw(lastHeartbeatResult: typeof LAST | null) {
  const config = fallbackOrchestratorConfig()
  render(
    <OrchestratorHeartbeatSection
      orchConfig={{ ...config, heartbeat: { ...config.heartbeat, enabled: true } }}
      onHeartbeatChange={vi.fn()}
      heartbeatRunning={false}
      lastHeartbeatResult={lastHeartbeatResult}
      onRunNow={vi.fn()}
    />,
  )
}

afterEach(cleanup)

describe('OrchestratorHeartbeatSection (PRD-293 US-106, US-107)', () => {
  it('draws no channel picker and says where reports go, with a link to Notifications', () => {
    draw(null)

    expect(screen.queryByText(/Notification Channel/i)).toBeNull()
    expect(screen.queryByText(/In-App Notification/i)).toBeNull()
    expect(screen.getByText(/Heartbeat reports go where/)).toHaveTextContent(
      'Heartbeat reports go where Notifications sends “Heartbeat complete”.',
    )
    expect(screen.getByRole('link', { name: 'Notifications' })).toHaveAttribute('href', '/settings/notifications')
  })

  it('draws the last result under Run Now', () => {
    draw(LAST)

    expect(screen.getByRole('button', { name: /Run Now/ })).toBeInTheDocument()
    expect(screen.getByText('Last Heartbeat Result')).toBeInTheDocument()
    expect(screen.getByText('All agents healthy')).toBeInTheDocument()
    expect(screen.getByText('120 tokens')).toBeInTheDocument()
  })

  it('draws no result before the first run', () => {
    draw(null)

    expect(screen.queryByText('Last Heartbeat Result')).toBeNull()
  })
})
