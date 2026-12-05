/**
 * PRD-293 §4.2 — the install-wide sub-tabs Limits and Logging, each mounted alone: each reads its own rows, shows
 * a failed read with Retry, saves every row of its category and resets its category alone. The cards "For the
 * whole install" are each section's own, tested with it (sections/models/, sections/voice/, sections/socials/).
 *
 * The sub-tabs are stand-ins (each has its own tests): each lists the keys it was given and offers Save and Reset.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(),
  bulkUpdateSettings: vi.fn(),
  resetSettingsToDefaults: vi.fn(),
}))

vi.mock('@/lib/api/system-settings', () => api)
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }))

interface StubProps {
  settings: { key: string }[]
  onSave: (updates: Record<string, string>) => Promise<void>
  onReset: () => Promise<void>
}

vi.mock('@/components/settings/APIRateLimitingSettingsTab', () => ({ default: (props: StubProps) => stub('limits', props) }))
vi.mock('@/components/settings/SystemLoggingSettingsTab', () => ({ default: (props: StubProps) => stub('logging', props) }))

function stub(name: string, { settings, onSave, onReset }: StubProps) {
  return (
    <div data-testid={`tab-${name}`}>
      <span>{settings.map((setting) => setting.key).join(',')}</span>
      <button type="button" onClick={() => void onSave({ requests_per_minute: '90' })}>Save</button>
      <button type="button" onClick={() => void onReset()}>Reset</button>
    </div>
  )
}

import { LimitsBody, LoggingBody } from '../install-bodies'

function row(id: number, category: string, key: string, value: string | null, defaultValue: string | null = null) {
  return { id, category, key, value, default_value: defaultValue }
}

const CATEGORIES = [
  {
    category: 'api_rate_limiting',
    total_count: 3,
    settings: [
      row(1, 'api_rate_limiting', 'requests_per_minute', '60'),
      row(2, 'api_rate_limiting', 'burst', null, '10'),
      row(3, 'api_rate_limiting', 'window', null, null),
    ],
  },
  { category: 'system_logging', total_count: 1, settings: [row(4, 'system_logging', 'log_level', 'info')] },
]

beforeEach(() => {
  api.getSettingsByCategory.mockReset().mockResolvedValue(CATEGORIES)
  api.bulkUpdateSettings.mockReset().mockResolvedValue({})
  api.resetSettingsToDefaults.mockReset().mockResolvedValue({ message: 'ok' })
})

afterEach(cleanup)

describe('a Platform section mounted alone', () => {
  it.each([
    ['Limits', LimitsBody, 'tab-limits', 'requests_per_minute,burst,window'],
    ['Logging', LoggingBody, 'tab-logging', 'log_level'],
  ] as const)('%s reads and shows its own category', async (_name, Body, testId, keys) => {
    render(<Body />)

    expect(await screen.findByTestId(testId)).toHaveTextContent(keys)
    expect(api.getSettingsByCategory).toHaveBeenCalledTimes(1)
  })

  it('says it is loading until the rows are read', () => {
    api.getSettingsByCategory.mockReturnValue(new Promise(() => {}))
    render(<LimitsBody />)

    expect(screen.getByRole('status')).toHaveTextContent('Loading system settings...')
    expect(screen.queryByTestId('tab-limits')).toBeNull()
  })

  it('shows a failed read with Retry, never an empty form, and Retry reads again', async () => {
    api.getSettingsByCategory.mockRejectedValueOnce(new Error('Service unavailable'))
    render(<LimitsBody />)

    expect(await screen.findByText('Service unavailable')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-limits')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('tab-limits')).toBeInTheDocument()
    expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2)
  })

  it('a save sends every row of the category, the edited value where there is one, then reads again', async () => {
    render(<LimitsBody />)
    fireEvent.click(within(await screen.findByTestId('tab-limits')).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.bulkUpdateSettings).toHaveBeenCalledTimes(1))
    expect(api.bulkUpdateSettings).toHaveBeenCalledWith([
      { id: 1, value: '90' },
      { id: 2, value: '10' },
      { id: 3, value: '' },
    ])
    await waitFor(() => expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2))
  })

  it('a save never sends a secret row: a secret is saved on its own', async () => {
    api.getSettingsByCategory.mockResolvedValue([
      {
        category: 'api_rate_limiting',
        total_count: 2,
        settings: [
          row(1, 'api_rate_limiting', 'requests_per_minute', '60'),
          { ...row(2, 'api_rate_limiting', 'signing_secret', null), is_sensitive: true },
        ],
      },
    ])
    render(<LimitsBody />)
    fireEvent.click(within(await screen.findByTestId('tab-limits')).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 1, value: '90' }]))
  })

  it('a reset returns only its own category to its defaults', async () => {
    render(<LoggingBody />)
    fireEvent.click(within(await screen.findByTestId('tab-logging')).getByRole('button', { name: 'Reset' }))

    await waitFor(() => expect(api.resetSettingsToDefaults).toHaveBeenCalledWith('system_logging'))
    expect(api.resetSettingsToDefaults).toHaveBeenCalledTimes(1)
  })

  it('offers no reset of every install setting at once', async () => {
    render(<LimitsBody />)
    await screen.findByTestId('tab-limits')

    expect(screen.queryByText(/Reset All Settings/i)).toBeNull()
  })
})
