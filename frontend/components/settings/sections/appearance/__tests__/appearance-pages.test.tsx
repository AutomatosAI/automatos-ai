/**
 * PRD-315 8.3, D2 — the two Appearance pages: a person's own (their theme and their look) and the workspace's (the
 * installed themes and the look every member starts from).
 *
 * - Each is one page of closed cards, theme first and look after, under one Open all.
 * - Each part reads for itself: a failed look leaves the themes in use, and a failed theme read leaves the look to
 *   change and save.
 * - An address that names a card (what the four old addresses are replaced with) opens it, and no other.
 * - An editor or viewer reads the workspace's page: no control in either part.
 * What each part does is in ../../look, ../../theme and ../../themes.
 */
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ComponentType } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getInstalledThemes: vi.fn(),
  getThemeSettings: vi.fn(),
  getActiveTheme: vi.fn(),
  putThemeChoice: vi.fn(),
  importTheme: vi.fn(),
  optInTheme: vi.fn(),
  setDefaultTheme: vi.fn(),
  compareThemeUpdate: vi.fn(),
  updateThemeInstall: vi.fn(),
  rollbackTheme: vi.fn(),
  uninstallTheme: vi.fn(),
  putThemeSettings: vi.fn(),
  getStudioLook: vi.fn(),
  putMyStudioLook: vi.fn(),
  putWorkspaceStudioLook: vi.fn(),
}))
const world = vi.hoisted(() => ({ role: 'owner', style: 'studio' }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/studio-look/check', () => ({ checkStudioColours: () => [], readableFix: () => '#000000' }))
vi.mock('@/lib/studio-look/tokens', async () => {
  const fixture = await import('@/lib/studio-look/__tests__/look-fixture')
  return { STUDIO_OWN_COLOURS: fixture.OWN_COLOURS, deriveStudioTokens: fixture.fakeTokens }
})
vi.mock('@/lib/studio-look/paint', async () => (await import('../../look/__tests__/look-world')).fakePaint)
vi.mock('@/lib/studio-look/fonts', async () => (await import('../../look/__tests__/look-world')).fakeWebFonts)
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: world.role } }),
}))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ style: world.style, setStyle: vi.fn() }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/appearance',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/ui/slider', () => ({ Slider: () => null }))

import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { useScrollToHash } from '@/components/settings/shell/use-scroll-to-hash'
import { installRow, renderWithQuery, themeSettings } from '@/components/settings/themes/__tests__/theme-fixtures'
import { lookState } from '@/lib/studio-look/__tests__/look-fixture'
import { group, pressSave, saveBar } from '../../look/__tests__/look-world'
import { AppearanceSection } from '../appearance-section'
import { WorkspaceAppearanceSection } from '../workspace-appearance-section'

const GROUPS = ['look-group-colours', 'look-group-fonts', 'look-group-shape', 'look-group-density']
const MY_CARDS = ['theme-choice', 'look-presets', 'look-saved', ...GROUPS]
const WORKSPACE_CARDS = ['themes-installed', 'themes-install', 'theme-settings', 'theme-pins', 'look-presets', ...GROUPS]
const PIN = { installId: 'pin-1', themeId: 'acme/hello', version: '1.0.0', pinnedVersion: null, pinnableVersions: ['1.0.0'] }

const header = (card: string) => within(screen.getByTestId(card)).getAllByRole('button')[0]
const openCards = (cards: readonly string[]) => cards.filter((card) => header(card).getAttribute('aria-expanded') === 'true')

/** The section as the shell draws it: an address's hash is followed once it is drawn. */
function open(Section: ComponentType<SectionBodyProps>, readOnly = false) {
  function InShell() {
    useScrollToHash()
    return <Section isOperator={false} readOnly={readOnly} />
  }
  return renderWithQuery(<InShell />)
}

beforeEach(() => {
  window.localStorage.clear()
  window.history.replaceState(null, '', '/settings/appearance')
  world.role = 'owner'
  world.style = 'studio'
  Object.values(api).forEach((mock) => mock.mockReset())
  api.getInstalledThemes.mockResolvedValue({ installs: [installRow()] })
  api.getActiveTheme.mockResolvedValue({ choice: 'studio', theme: null })
  api.getThemeSettings.mockResolvedValue(themeSettings({ pins: [PIN] }))
  api.getStudioLook.mockResolvedValue(lookState({ mayManage: true }))
  api.putMyStudioLook.mockResolvedValue(lookState())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('one page of closed cards', () => {
  it.each([
    ['a person’s own', AppearanceSection, 'look-editor-mine', MY_CARDS],
    ['the workspace’s', WorkspaceAppearanceSection, 'look-editor-workspace', WORKSPACE_CARDS],
  ] as const)('%s: the themes, then the look, under one Open all', async (_name, Section, editor, cards) => {
    open(Section)
    await screen.findByTestId(editor)
    await screen.findByTestId(cards[0])
    const drawn = [...document.querySelectorAll('[data-testid]')].map((each) => each.getAttribute('data-testid') ?? '')
    expect(drawn.filter((id) => cards.includes(id))).toEqual(cards)
    expect(openCards(cards)).toEqual([])
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    expect(openCards(cards)).toEqual(cards)
  })

  it('under an installed theme the own page keeps the theme choice and sends the look to Make it yours', async () => {
    world.style = 'theme:install:11111111-1111-4111-8111-111111111111'
    open(AppearanceSection)
    expect(await screen.findByTestId('theme-choice')).toBeInTheDocument()
    expect(within(screen.getByTestId('look-theme-note')).getByRole('link', { name: 'Make it yours' })).toHaveAttribute('href', '/looks')
    expect(api.getStudioLook).not.toHaveBeenCalled()
  })
})

describe('each part reads for itself', () => {
  it('the theme part is not drawn afresh when the look arrives', async () => {
    let arrive: (look: unknown) => void = () => undefined
    api.getStudioLook.mockReturnValue(new Promise((resolve) => { arrive = resolve }))
    open(WorkspaceAppearanceSection)
    const installed = await screen.findByTestId('themes-installed')
    expect(screen.queryByTestId('look-editor-workspace')).toBeNull()
    arrive(lookState({ mayManage: true }))
    await screen.findByTestId('look-editor-workspace')
    expect(screen.getByTestId('themes-installed')).toBe(installed)
  })

  it('a failed look keeps the theme to choose, says so and has no Save', async () => {
    api.getStudioLook.mockRejectedValueOnce(new Error('offline'))
    open(AppearanceSection)
    expect(await screen.findByText('Your look did not load')).toBeInTheDocument()
    expect(await screen.findByTestId('theme-choice')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('look-editor-mine')).toBeInTheDocument()
    expect(screen.queryByText('Your look did not load')).toBeNull()
  })

  it('failed themes leave the look to change and save', async () => {
    api.getInstalledThemes.mockRejectedValue(new Error('offline'))
    open(AppearanceSection)
    expect(await screen.findByText('Theme did not load')).toBeInTheDocument()
    await screen.findByTestId('look-editor-mine')
    fireEvent.click(header('look-group-density'))
    fireEvent.click(group('density').getByRole('radio', { name: 'Compact' }))
    await pressSave()
    expect(api.putMyStudioLook).toHaveBeenCalledWith({ fields: { density: 'compact' }, saved: [] })
  })
})

describe('an address that names a card opens it', () => {
  it.each([
    ['#theme', AppearanceSection, MY_CARDS, 'theme-choice'],
    ['#look', AppearanceSection, MY_CARDS, 'look-presets'],
    ['#themes', WorkspaceAppearanceSection, WORKSPACE_CARDS, 'themes-installed'],
    ['#look', WorkspaceAppearanceSection, WORKSPACE_CARDS, 'look-presets'],
  ] as const)('%s', async (hash, Section, cards, opened) => {
    window.history.replaceState(null, '', `/settings/appearance${hash}`)
    open(Section)
    await screen.findByTestId('look-presets')
    await screen.findByTestId(cards[0])
    await waitFor(() => expect(openCards(cards)).toEqual([opened]))
  })
})

describe('who may change the workspace page (PRD-293 D29)', () => {
  it.each(['editor', 'viewer'])('%s reads both parts, with no control in either', async (role) => {
    world.role = role
    open(WorkspaceAppearanceSection, true)
    await screen.findByTestId('look-editor-workspace')
    await screen.findByTestId('themes-installed')
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    expect(screen.queryAllByRole('switch')).toHaveLength(0)
    expect(screen.queryAllByRole('combobox')).toHaveLength(0)
    expect(screen.queryByTestId('theme-manage-actions')).toBeNull()
    expect(screen.queryByTestId('install-theme-input')).toBeNull()
    expect(screen.queryByTestId('look-reset')).toBeNull()
    expect(screen.getByTestId('theme-settings')).toHaveTextContent('Owners and admins')
  })
})
