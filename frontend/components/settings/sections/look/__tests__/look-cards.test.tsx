/**
 * PRD-315 1.10, 1.13, 8.3 — the look's cards on the two Appearance pages, a person's own and the workspace's.
 *
 * - Every card starts closed and says what it holds, with the live preview still beside them; Open all and
 *   Close all act on the presets and the saved looks too.
 * - Closed, Presets says the look the draft is based on, and Colours says when a pair does not read (Save is off
 *   then, so the reason must not be behind a closed card).
 * - The two pages share one editor and keep two memories: a card opened on one stays closed on the other.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getStudioLook: vi.fn(), putMyStudioLook: vi.fn(), putWorkspaceStudioLook: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
const checks = vi.hoisted(() => ({ errors: [] as unknown[] }))
vi.mock('@/lib/studio-look/check', () => ({ checkStudioColours: () => checks.errors, readableFix: () => '#000000' }))
vi.mock('@/lib/studio-look/tokens', async () => {
  const fixture = await import('@/lib/studio-look/__tests__/look-fixture')
  return { STUDIO_OWN_COLOURS: fixture.OWN_COLOURS, deriveStudioTokens: fixture.fakeTokens }
})
vi.mock('@/lib/studio-look/paint', async () => (await import('./look-world')).fakePaint)
vi.mock('@/lib/studio-look/fonts', async () => (await import('./look-world')).fakeWebFonts)
// No workspace is open, so the page's theme part reads nothing and stays loading: these tests are the look's.
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: null }), useWorkspaceOptional: () => null }))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ style: 'studio' }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => '/settings/appearance' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/ui/slider', () => ({ Slider: () => null }))

import { PLAIN_LOOK, lookState } from '@/lib/studio-look/__tests__/look-fixture'
import { AppearanceSection } from '../../appearance/appearance-section'
import { WorkspaceAppearanceSection } from '../../appearance/workspace-appearance-section'
import { openAllCards, pickPreset, renderSection, serveLook } from './look-world'

const GROUP_CARDS = ['look-group-colours', 'look-group-fonts', 'look-group-shape', 'look-group-density']
const MINE_CARDS = ['look-presets', 'look-saved', ...GROUP_CARDS]
const SAVED = { id: 'calm-aaaaaa', name: 'Calm', look: PLAIN_LOOK }
const FAILING_PAIR = { code: 'contrast', path: 'colours.light.text', message: 'Text on background does not read.' }

const header = (card: string) => within(screen.getByTestId(card)).getAllByRole('button')[0]
const summaryOf = (card: string) => within(screen.getByTestId(card)).getByTestId('card-summary')

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
  checks.errors = []
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the cards of the look editor start closed (PRD-315 1.13)', () => {
  it('each says what it holds, and the live preview stays', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK, saved: [SAVED] }))
    renderSection(AppearanceSection)
    await screen.findByTestId('look-editor-mine')
    for (const card of MINE_CARDS) expect(header(card)).toHaveAttribute('aria-expanded', 'false')
    expect(summaryOf('look-presets')).toHaveTextContent('Workspace look')
    expect(summaryOf('look-saved')).toHaveTextContent('1 saved look')
    for (const card of GROUP_CARDS) expect(summaryOf(card)).not.toBeEmptyDOMElement()
    expect(screen.getByTestId('look-preview-region')).toBeVisible()
  })

  it('Open all and Close all act on Presets and the saved looks too', async () => {
    serveLook(api, lookState({ saved: [] }))
    renderSection(AppearanceSection)
    await screen.findByTestId('look-editor-mine')
    expect(summaryOf('look-saved')).toHaveTextContent('None saved yet')
    openAllCards()
    for (const card of MINE_CARDS) expect(header(card)).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    for (const card of MINE_CARDS) expect(header(card)).toHaveAttribute('aria-expanded', 'false')
  })

  it('Presets says the preset the draft is based on once one is picked', async () => {
    serveLook(api, lookState())
    renderSection(AppearanceSection)
    await screen.findByTestId('look-editor-mine')
    openAllCards()
    pickPreset('Plain')
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    expect(summaryOf('look-presets')).toHaveTextContent('Based on Plain')
  })

  it('Colours says a pair does not read while it is closed', async () => {
    checks.errors = [FAILING_PAIR]
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await screen.findByTestId('look-editor-mine')
    expect(summaryOf('look-group-colours')).toHaveTextContent('Light. One pair does not read.')
  })
})

describe('the two Appearance pages keep their cards apart (PRD-315 1.10)', () => {
  it('a card opened on the own page comes back open there, and stays closed on the workspace page', async () => {
    serveLook(api, lookState({ mayManage: true }))
    const look = renderSection(AppearanceSection)
    await screen.findByTestId('look-editor-mine')
    fireEvent.click(header('look-group-fonts'))
    look.unmount()

    const workspace = renderSection(WorkspaceAppearanceSection)
    await screen.findByTestId('look-editor-workspace')
    expect(header('look-group-fonts')).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByTestId('look-saved')).toBeNull()
    workspace.unmount()

    renderSection(AppearanceSection)
    await screen.findByTestId('look-editor-mine')
    expect(header('look-group-fonts')).toHaveAttribute('aria-expanded', 'true')
    expect(header('look-presets')).toHaveAttribute('aria-expanded', 'false')
  })
})
