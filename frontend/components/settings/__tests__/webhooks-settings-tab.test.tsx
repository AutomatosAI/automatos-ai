/**
 * Settings → Webhooks — the workspace's webhook address.
 *
 * The server gives the address to the workspace's owners and admins and leaves it out for every
 * other role. The screen shows it when it is there, and otherwise says who can see it; the rest of
 * the screen is the same for everyone.
 */
import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import React from 'react'

const workspaceState = vi.hoisted(() => ({ current: null as Record<string, unknown> | null }))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: workspaceState.current, isLoading: false }),
}))

import WebhooksSettingsTab, { WEBHOOK_ADDRESS_HIDDEN_TEXT, WORKSPACE_NOT_LOADED_TEXT } from '../WebhooksSettingsTab'

const ADDRESS = 'https://api.example.test/api/webhooks/ws/abcd'

function workspace(role: string, webhookUrl?: string) {
  return { id: 'ws-1', name: 'Acme', slug: 'acme', plan: 'basic', role, planLimits: {}, webhookUrl }
}

describe('WebhooksSettingsTab (Settings → Webhooks)', () => {
  it('shows the address when the server gives it', () => {
    workspaceState.current = workspace('admin', ADDRESS)
    render(<WebhooksSettingsTab />)

    expect(screen.getByDisplayValue(ADDRESS)).toBeInTheDocument()
    expect(screen.queryByText(WEBHOOK_ADDRESS_HIDDEN_TEXT)).not.toBeInTheDocument()
  })

  it('says who can see the address when the server leaves it out', () => {
    workspaceState.current = workspace('viewer')
    render(<WebhooksSettingsTab />)

    expect(screen.getByText(WEBHOOK_ADDRESS_HIDDEN_TEXT)).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument()
    expect(screen.getByText('Playbook Webhooks')).toBeInTheDocument()
  })

  it('says the workspace did not load when there is none', () => {
    workspaceState.current = null
    render(<WebhooksSettingsTab />)

    expect(screen.getByText(WORKSPACE_NOT_LOADED_TEXT)).toBeInTheDocument()
    expect(screen.queryByText(WEBHOOK_ADDRESS_HIDDEN_TEXT)).not.toBeInTheDocument()
  })
})
