/**
 * PRD-307 §4.3 — "Versions and tests" on Auto's Personality card: it is about Auto's own words, is there whatever the
 * personality, starts with a custom soul typed and not saved yet, waits while a ready personality is unsaved, and is not
 * drawn for someone who may not change Auto. After a version went live, the unsaved words are dropped and Auto's
 * settings are read again.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/settings/auto-settings', () => ({
  AUTO_SETTINGS_PATH: '/api/workspaces/current/orchestrator',
  isStored: (facts: { stored: readonly string[] }, path: string) => facts.stored.includes(path),
  resetAutoSetting: vi.fn(),
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => '/settings/auto' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@/hooks/use-model-policy', () => ({ useModelPolicy: () => ({ locked: false }) }))
vi.mock('@/components/settings/what-auto-depends-on', () => import('./depends-on-double'))
vi.mock('@/components/models/model-field', () => ({ ModelField: () => null }))
vi.mock('@/components/prompts/versions-and-tests', () => import('@/components/prompts/__tests__/trigger-double'))

import { WENT_LIVE, givenTo } from '@/components/prompts/__tests__/trigger-double'
import { PRESET_NOTE } from '@/components/prompts/copy'
import { PERSONALITY_PRESETS } from '@/components/settings/orchestrator-settings-config'
import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { SOUL_PLACEHOLDER } from '../copy'
import { ROUTE, asked, autoRead, renderAuto, serve } from './auto-fixture'

const CUSTOM = { personality_mode: 'custom', custom_soul: 'Speak plainly.' }

async function personality(readOnly = false) {
  renderAuto(readOnly)
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
  return within(await screen.findByTestId('auto-card-personality'))
}

const versions = () => screen.getByTestId('versions-auto')

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Versions and tests on Auto’s personality', () => {
  it('is there for a ready personality, and says a version becomes a custom one', async () => {
    serve(api)
    await personality()
    expect(givenTo(versions())).toEqual({
      kind: 'agent_persona', target: 'auto', unsavedWords: null, held: false, note: PRESET_NOTE,
    })
  })

  it('starts with the soul typed and not saved yet', async () => {
    serve(api, { read: autoRead(CUSTOM) })
    const card = await personality()
    fireEvent.change(card.getByPlaceholderText(SOUL_PLACEHOLDER), { target: { value: 'Speak very plainly.' } })
    expect(givenTo(versions())).toMatchObject({ unsavedWords: 'Speak very plainly.', held: false })
  })

  it('waits while a ready personality is not saved yet', async () => {
    serve(api, { read: autoRead(CUSTOM) })
    const card = await personality()
    fireEvent.click(card.getByText(PERSONALITY_PRESETS.friendly.label))
    expect(givenTo(versions())).toMatchObject({ unsavedWords: null, held: true })
  })

  it('drops the unsaved words and reads Auto again after a version went live', async () => {
    serve(api, { read: autoRead(CUSTOM) })
    const card = await personality()
    fireEvent.change(card.getByPlaceholderText(SOUL_PLACEHOLDER), { target: { value: 'Half a thought' } })
    expect(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeInTheDocument()
    const before = asked(api, 'get').filter((path) => path === ROUTE).length
    serve(api, { read: autoRead({ ...CUSTOM, custom_soul: WENT_LIVE }) })
    await act(async () => { fireEvent.click(screen.getByText('went live')) })
    await waitFor(() => expect(card.getByPlaceholderText(SOUL_PLACEHOLDER)).toHaveValue(WENT_LIVE))
    expect(asked(api, 'get').filter((path) => path === ROUTE).length).toBeGreaterThan(before)
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('is not drawn for someone who may not change Auto', async () => {
    serve(api)
    await personality(true)
    expect(screen.queryByTestId('versions-auto')).toBeNull()
  })
})
