/**
 * PRD-293 §4.2, §4.9 — the install-wide sub-tabs, each mounted alone: each reads its own rows, shows a failed
 * read with Retry, saves every row of its category, resets its category alone, and the ones that sit on a
 * workspace section are drawn in the card "For the whole install".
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
vi.mock('@/components/settings/ComposioDenyListTab', () => ({ default: (props: StubProps) => stub('composio', props) }))
vi.mock('@/components/settings/VoiceLiveArmingTab', () => ({ default: (props: StubProps) => stub('voice', props) }))
vi.mock('@/components/settings/SocialsSettingsTab', () => ({ default: (props: StubProps) => stub('socials', props) }))
vi.mock('@/components/settings/BackendAPIKeysSettingsTab', () => ({ default: () => <div data-testid="tab-provider-keys" /> }))
vi.mock('@/components/settings/modules/add-module', () => ({ AddModule: () => <div data-testid="add-module" /> }))
vi.mock('@/components/settings/LLMModelsSettingsTab', () => ({
  default: ({ systemSettings, embeddingsSettings }: { systemSettings: { key: string }[]; embeddingsSettings: { key: string }[] }) => (
    <div data-testid="tab-system-models">
      {[...systemSettings, ...embeddingsSettings].map((setting) => setting.key).join(',')}
    </div>
  ),
}))

function stub(name: string, { settings, onSave, onReset }: StubProps) {
  return (
    <div data-testid={`tab-${name}`}>
      <span>{settings.map((setting) => setting.key).join(',')}</span>
      <button type="button" onClick={() => void onSave({ requests_per_minute: '90' })}>Save</button>
      <button type="button" onClick={() => void onReset()}>Reset</button>
    </div>
  )
}

import { toast } from 'sonner'

import {
  BlockedActionsBody,
  LimitsBody,
  LoggingBody,
  ModelsInstallCard,
  SectionInstallCard,
  SocialsInstallCard,
  VoiceInstallCard,
} from '../install-bodies'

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
  { category: 'composio', total_count: 1, settings: [row(5, 'composio', 'deny_list', '[]')] },
  { category: 'system_llm', total_count: 1, settings: [row(6, 'system_llm', 'default_model', 'm')] },
  { category: 'embeddings', total_count: 1, settings: [row(7, 'embeddings', 'embedding_model', 'e')] },
  { category: 'voice', total_count: 1, settings: [row(8, 'voice', 'voice_live', 'off')] },
  { category: 'socials', total_count: 1, settings: [row(9, 'socials', 'socials_on', 'true')] },
]

beforeEach(() => {
  api.getSettingsByCategory.mockReset().mockResolvedValue(CATEGORIES)
  api.bulkUpdateSettings.mockReset().mockResolvedValue({})
  api.resetSettingsToDefaults.mockReset().mockResolvedValue({ message: 'ok' })
  vi.mocked(toast.error).mockClear()
})

afterEach(cleanup)

describe('a Platform section mounted alone', () => {
  it.each([
    ['Limits', LimitsBody, 'tab-limits', 'requests_per_minute,burst,window'],
    ['Logging', LoggingBody, 'tab-logging', 'log_level'],
    ['Blocked actions', BlockedActionsBody, 'tab-composio', 'deny_list'],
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

  it("a save the server refuses shows the server's sentence", async () => {
    const sentence = 'Choose at least 30 requests a minute. A lower limit would refuse the requests the app\'s own pages make.'
    api.bulkUpdateSettings.mockRejectedValueOnce(Object.assign(new Error(sentence), { status: 422 }))
    render(<LimitsBody />)
    fireEvent.click(within(await screen.findByTestId('tab-limits')).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(sentence))
  })

  it('a save that fails for another reason says only that it failed', async () => {
    api.bulkUpdateSettings.mockRejectedValueOnce(Object.assign(new Error('Internal server error'), { status: 500 }))
    render(<LimitsBody />)
    fireEvent.click(within(await screen.findByTestId('tab-limits')).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Failed to save api_rate_limiting settings'))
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

describe('the install cards on workspace sections (§4.9)', () => {
  it("Models' card holds System & Embeddings and the install's provider keys, marked for the whole install", async () => {
    render(<ModelsInstallCard />)

    const card = screen.getByRole('region', { name: 'For the whole install' })
    expect(await within(card).findByTestId('tab-system-models')).toHaveTextContent('default_model,embedding_model')
    expect(within(card).getByTestId('tab-provider-keys')).toBeInTheDocument()
  })

  it.each([
    ['Voice', VoiceInstallCard, 'tab-voice', 'voice_live'],
    ['Socials', SocialsInstallCard, 'tab-socials', 'socials_on'],
  ] as const)("%s's card holds the install's own rows", async (_name, Card, testId, keys) => {
    render(<Card />)

    const card = screen.getByTestId('settings-install-card')
    expect(card).toHaveAccessibleName('For the whole install')
    expect(await within(card).findByTestId(testId)).toHaveTextContent(keys)
  })
})

describe("the open section's install card (§4.1)", () => {
  it.each([
    ['models', 'tab-system-models'],
    ['modules', 'add-module'],
    ['voice', 'tab-voice'],
    ['socials', 'tab-socials'],
  ] as const)('the operator gets %s’s card', async (id, testId) => {
    render(<SectionInstallCard id={id} isOperator />)

    const card = screen.getByRole('region', { name: 'For the whole install' })
    expect(await within(card).findByTestId(testId)).toBeInTheDocument()
  })

  it('nobody else gets one, and a section without one draws nothing', () => {
    const { container, rerender } = render(<SectionInstallCard id="models" isOperator={false} />)
    expect(container).toBeEmptyDOMElement()

    rerender(<SectionInstallCard id="modules" isOperator={false} />)
    expect(container).toBeEmptyDOMElement()

    rerender(<SectionInstallCard id="auto" isOperator />)
    expect(container).toBeEmptyDOMElement()
  })
})
