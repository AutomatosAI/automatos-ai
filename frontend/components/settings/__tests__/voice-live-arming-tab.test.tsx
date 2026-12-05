/**
 * PRD-293 US-109: the Voice sub-tab under one rule for a secret.
 *
 * The server sends no secret's value: each secret row shows Set or Not set, and when
 * and by whom. Replace opens an empty field with its own Save key; Remove asks once.
 * The section's Save sends the switch and the agent id, never a secret.
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({
  saveSecret: vi.fn(),
  removeSecret: vi.fn(),
}))

vi.mock('@/lib/api/system-settings', () => api)
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import VoiceLiveArmingTab from '../VoiceLiveArmingTab'
import type { SystemSetting } from '@/lib/api/system-settings'

const SET_AT = '2026-12-05T10:00:00Z'

function row(id: number, key: string, over: Partial<SystemSetting> = {}): SystemSetting {
  return {
    id,
    category: 'voice',
    key,
    value: null,
    value_type: 'string',
    description: null,
    is_sensitive: false,
    is_required: false,
    default_value: null,
    validation_rules: null,
    created_at: SET_AT,
    updated_at: SET_AT,
    created_by: 'prd207',
    is_set: false,
    set_at: null,
    set_by_name: null,
    ...over,
  }
}

const SETTINGS: SystemSetting[] = [
  row(1, 'live_enabled', { value: 'false', value_type: 'boolean', is_set: true }),
  row(2, 'retell_api_key', { is_sensitive: true, is_set: true, set_at: SET_AT, set_by_name: 'Ana' }),
  row(3, 'retell_webhook_secret', { is_sensitive: true }),
  row(4, 'retell_agent_id', { value: 'agent_1', is_set: true }),
]

function renderTab(onSave = vi.fn()) {
  render(<VoiceLiveArmingTab settings={SETTINGS} onSave={onSave} saving={false} onReset={vi.fn()} />)
  return onSave
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('VoiceLiveArmingTab (PRD-293 US-109)', () => {
  it('shows each secret as Set or Not set, with who set it, and asks for no value', () => {
    renderTab()

    expect(screen.getByText('Set')).toBeInTheDocument()
    expect(screen.getByText('Not set')).toBeInTheDocument()
    expect(screen.getByText(/by Ana/)).toBeInTheDocument()
    expect(document.querySelector('input[type="password"]')).toBeNull()
    expect(screen.getByDisplayValue('agent_1')).toBeInTheDocument()
  })

  it('saves the section without any secret', () => {
    const onSave = renderTab()

    fireEvent.click(screen.getByRole('button', { name: /save voice settings/i }))

    expect(onSave).toHaveBeenCalledWith({ live_enabled: 'false', retell_agent_id: 'agent_1' })
  })

  it('replaces a secret on its own and sends no empty key', async () => {
    api.saveSecret.mockResolvedValue(row(3, 'retell_webhook_secret', {
      is_sensitive: true, is_set: true, set_at: SET_AT, set_by_name: 'Bo',
    }))
    renderTab()

    fireEvent.click(screen.getAllByRole('button', { name: 'Replace' })[1])
    const field = screen.getByLabelText(/new retell webhook signing key/i) as HTMLInputElement
    expect(field.type).toBe('password')
    expect(field.value).toBe('')
    expect(screen.getByRole('button', { name: 'Save key' })).toBeDisabled()

    fireEvent.change(field, { target: { value: '   ' } })
    expect(screen.getByRole('button', { name: 'Save key' })).toBeDisabled()

    fireEvent.change(field, { target: { value: 'whsec-new' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }))

    await waitFor(() => expect(screen.getByText(/by Bo/)).toBeInTheDocument())
    expect(api.saveSecret).toHaveBeenCalledWith(3, 'whsec-new')
    expect(screen.queryByText('Not set')).toBeNull()
  })

  it('removes a secret only after asking once', async () => {
    api.removeSecret.mockResolvedValue(row(2, 'retell_api_key', { is_sensitive: true }))
    renderTab()

    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    expect(api.removeSecret).not.toHaveBeenCalled()
    expect(screen.getByText(/remove the retell api key\?/i)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Remove key' }))

    await waitFor(() => expect(screen.getAllByText('Not set')).toHaveLength(2))
    expect(api.removeSecret).toHaveBeenCalledTimes(1)
    expect(api.removeSecret).toHaveBeenCalledWith(2)
  })

  it('offers no Remove for a secret that is not set', () => {
    renderTab()

    expect(screen.getAllByRole('button', { name: 'Replace' })).toHaveLength(2)
    expect(screen.getAllByRole('button', { name: 'Remove' })).toHaveLength(1)
  })
})
