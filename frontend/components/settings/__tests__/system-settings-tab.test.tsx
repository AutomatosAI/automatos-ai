/**
 * PRD-293 US-102: System Settings loses the screens and fields nothing reads.
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(),
  bulkUpdateSettings: vi.fn(),
  resetSettingsToDefaults: vi.fn(),
}))

vi.mock('@/lib/api/system-settings', () => api)
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }))

vi.mock('../LLMModelsSettingsTab', () => ({ default: () => <div data-testid="llm-models-tab" /> }))
vi.mock('../SystemLoggingSettingsTab', () => ({ default: () => null }))
vi.mock('../APIRateLimitingSettingsTab', () => ({ default: () => null }))
vi.mock('../BackendAPIKeysSettingsTab', () => ({ default: () => null }))
vi.mock('../CredentialAuditTab', () => ({ CredentialAuditTab: () => null }))
vi.mock('../SystemPromptsTab', () => ({ SystemPromptsTab: () => null }))
vi.mock('../SystemIconsSettingsTab', () => ({ SystemIconsSettingsTab: () => null }))
vi.mock('../VoiceLiveArmingTab', () => ({ default: () => null }))
vi.mock('../SocialsSettingsTab', () => ({ default: () => null }))
vi.mock('../ComposioDenyListTab', () => ({ default: () => null }))

import SystemSettingsTab from '../SystemSettingsTab'
import SystemLoggingSettingsTab from '../SystemLoggingSettingsTab'
import type { SystemSetting } from '@/lib/api/system-settings'

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('SystemSettingsTab (PRD-293 US-102)', () => {
  async function renderLoaded() {
    api.getSettingsByCategory.mockResolvedValue([])
    render(<SystemSettingsTab />)
    await waitFor(() => expect(screen.getByRole('tab', { name: /system & embeddings/i })).toBeTruthy())
  }

  it('has no General sub-tab and opens on its first remaining one', async () => {
    await renderLoaded()

    expect(screen.queryByRole('tab', { name: /^general$/i })).toBeNull()
    const tabs = screen.getAllByRole('tab')
    expect(tabs[0].textContent).toMatch(/system & embeddings/i)
    expect(tabs[0].getAttribute('aria-selected')).toBe('true')
    expect(screen.getByTestId('llm-models-tab')).toBeTruthy()
  })

  it('has no Reset All Settings to Defaults action and no head badges', async () => {
    await renderLoaded()

    expect(screen.queryByText(/reset all settings to defaults/i)).toBeNull()
    expect(screen.queryByText(/global actions/i)).toBeNull()
    expect(screen.queryByText(/\d+ Categories/)).toBeNull()
    expect(screen.queryByText(/\d+ Sensitive/)).toBeNull()
  })
})

function row(key: string, value: string): SystemSetting {
  return {
    id: key,
    category: 'system_logging',
    key,
    value,
    default_value: value,
    value_type: 'string',
    description: null,
    is_sensitive: false,
    is_required: false,
  } as unknown as SystemSetting
}

describe('SystemLoggingSettingsTab (PRD-293 US-102)', () => {
  it('shows the level and the format and none of the removed fields', () => {
    const settings = [
      row('log_level', 'INFO'),
      row('log_format', 'json'),
      row('log_file_path', '/var/log/app.log'),
      row('log_max_size', '100'),
      row('log_async', 'true'),
    ]
    render(<SystemLoggingSettingsTab settings={settings} onSave={vi.fn()} saving={false} onReset={vi.fn()} />)

    expect(screen.getByText('Log Level')).toBeTruthy()
    expect(screen.getByText('Log Format')).toBeTruthy()
    for (const gone of [/log file path/i, /max log file size/i, /backup count/i, /rotation interval/i,
      /retention days/i, /compress old logs/i, /buffer size/i, /flush interval/i, /async logging/i, /queue size/i]) {
      expect(screen.queryByText(gone)).toBeNull()
    }
  })
})
