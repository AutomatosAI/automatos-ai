/**
 * PRD-293 US-410 — Settings → Icons on the section frame: it draws each place's icon and the style in use from
 * the read; a failed read shows the failed card with Retry and no form and no Save, and Retry reads again;
 * read-only draws each icon's name as text, with no picker, no style tiles and no Save; Save sends the list as
 * read with only the changed places set; a refused save says why and keeps the change; Discard puts it back;
 * leaving with a change asks; a style is saved at once.
 */
import { existsSync } from 'node:fs'
import path from 'node:path'
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getSystemConfigKey: vi.fn(), updateSystemConfigKey: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/icons',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/shared/premium-icon', () => ({ PremiumIcon: ({ name }: { name: string }) => <i data-icon={name} /> }))
vi.mock('@/components/shared/icon-selector', () => ({
  IconSelector: ({ value, onChange }: { value: string | null; onChange: (next: string | null) => void }) => (
    <span>
      <span data-testid="picker-value">{value ?? 'none'}</span>
      <button type="button" onClick={() => onChange('rocket')}>Pick rocket</button>
      <button type="button" onClick={() => onChange(null)}>Clear</button>
    </span>
  ),
}))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { ICON_GROUPS, ICON_STYLES, groupSummary } from '../copy'
import { IconsSection } from '../icons-section'

const STORED = {
  system_icon_mappings: { nav_chat: 'brain', nav_rooms: 'hash', communication_agent: 'chat-bubble' },
  active_icon_style: 'core-line-blue',
}

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

function answer(stored: Record<string, unknown> = STORED) {
  api.getSystemConfigKey.mockImplementation(async (key: string) => ({ config_key: key, config_value: stored[key] }))
}

function renderSection(readOnly = false, extra: ReactNode = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <IconsSection isOperator readOnly={readOnly} />
      {extra}
    </QueryClientProvider>,
  )
}

/** The place's row, its card opened: the cards start closed (PRD-315 1.13). */
async function place(id: string) {
  const row = await screen.findByTestId(`icon-place-${id}`)
  fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
  return within(row)
}

const cardHeader = (group: string) => within(screen.getByTestId(`icon-group-${group}`)).getAllByRole('button')[0]

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

beforeEach(() => {
  window.localStorage.clear()
  api.getSystemConfigKey.mockReset()
  api.updateSystemConfigKey.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Icons, read', () => {
  it('draws each place, the style in use and the count from the read; an older place name shows at its new place', async () => {
    answer()
    renderSection()
    expect((await place('nav_chat')).getByTestId('picker-value')).toHaveTextContent('brain')
    expect((await place('communication')).getByTestId('picker-value')).toHaveTextContent('chat-bubble')
    expect(screen.getByTestId('icon-style-core-line-blue')).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByTestId('icon-style-default')).toHaveAttribute('aria-pressed', 'false')
    expect(screen.getByTestId('icons-facts')).toHaveTextContent('2 of 50 places have an icon.')
    expect(saveBar()).toBeNull()
  })

  it('shows the failed card with Retry and no form when the read fails; Retry reads again', async () => {
    api.getSystemConfigKey.mockRejectedValue(new Error('offline'))
    renderSection()
    expect(await screen.findByText('Icons did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('icon-place-nav_chat')).toBeNull()
    expect(screen.queryByTestId('icon-style-card')).toBeNull()
    expect(saveBar()).toBeNull()
    answer()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('icon-place-nav_chat')).toBeInTheDocument()
  })

  it('draws every icon as text when read-only: no picker, no style tiles, no Save', async () => {
    answer()
    renderSection(true)
    expect((await place('nav_chat')).getByTestId('setting-row-value')).toHaveTextContent('brain')
    expect((await place('nav_team')).getByTestId('setting-row-value')).toHaveTextContent('Not set')
    expect(screen.queryByRole('button', { name: 'Pick rocket' })).toBeNull()
    expect(screen.queryByTestId('icon-styles')).toBeNull()
    expect(screen.getByTestId('icon-style-card')).toHaveTextContent('Core Line, Blue')
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Icons, its cards (PRD-315 1.10, 1.13)', () => {
  it('starts every group closed with how many of its places have an icon, and opens and closes them all', async () => {
    answer()
    renderSection()
    await screen.findByTestId('icon-group-sidebar')
    for (const group of ICON_GROUPS) expect(cardHeader(group.id)).toHaveAttribute('aria-expanded', 'false')
    expect(within(screen.getByTestId('icon-group-sidebar')).getByTestId('card-summary')).toHaveTextContent(groupSummary(1, 12))
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    for (const group of ICON_GROUPS) expect(cardHeader(group.id)).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    for (const group of ICON_GROUPS) expect(cardHeader(group.id)).toHaveAttribute('aria-expanded', 'false')
  })

  it('comes back with the groups as they were left', async () => {
    answer()
    const { unmount } = renderSection()
    await screen.findByTestId('icon-group-skills')
    fireEvent.click(cardHeader('skills'))
    unmount()
    renderSection()
    await screen.findByTestId('icon-group-skills')
    expect(cardHeader('skills')).toHaveAttribute('aria-expanded', 'true')
    expect(cardHeader('sidebar')).toHaveAttribute('aria-expanded', 'false')
  })
})

describe('Settings → Icons, the icon list', () => {
  it('Save sends the list as read with only the changed place set, then the bar goes', async () => {
    answer()
    api.updateSystemConfigKey.mockResolvedValue({})
    renderSection()
    fireEvent.click((await place('nav_chat')).getByRole('button', { name: 'Pick rocket' }))
    expect(saveBar()).toHaveTextContent('on Sidebar')
    expect(within(screen.getByTestId('icon-group-sidebar')).getByTestId('unsaved-chip')).toBeInTheDocument()
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(api.updateSystemConfigKey).toHaveBeenCalledOnce()
    expect(api.updateSystemConfigKey).toHaveBeenCalledWith('system_icon_mappings', {
      nav_chat: 'rocket', nav_rooms: 'hash', communication: 'chat-bubble',
    })
    await waitFor(() => expect(saveBar()).toBeNull())
    expect((await place('nav_chat')).getByTestId('picker-value')).toHaveTextContent('rocket')
  })

  it('a choice that puts the saved icon back is no change', async () => {
    answer()
    renderSection()
    const team = await place('nav_team')
    fireEvent.click(team.getByRole('button', { name: 'Pick rocket' }))
    expect(saveBar()).not.toBeNull()
    fireEvent.click(team.getByRole('button', { name: 'Clear' }))
    expect(saveBar()).toBeNull()
  })

  it('a refused save says why and keeps the change', async () => {
    answer()
    api.updateSystemConfigKey.mockRejectedValue(refusal(422, 'system_icon_mappings must be a JSON object'))
    renderSection()
    fireEvent.click((await place('nav_chat')).getByRole('button', { name: 'Pick rocket' }))
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(within(saveBar() as HTMLElement).getByRole('alert'))
      .toHaveTextContent('The icon list was not saved: system_icon_mappings must be a JSON object.')
    expect((await place('nav_chat')).getByTestId('picker-value')).toHaveTextContent('rocket')
  })

  it('Discard puts every place back', async () => {
    answer()
    renderSection()
    fireEvent.click((await place('nav_chat')).getByRole('button', { name: 'Pick rocket' }))
    fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Discard' }))
    expect(saveBar()).toBeNull()
    expect((await place('nav_chat')).getByTestId('picker-value')).toHaveTextContent('brain')
  })

  it('asks before leaving the section with a change', async () => {
    answer()
    renderSection(false, <a href="/settings/about">About</a>)
    fireEvent.click((await place('nav_chat')).getByRole('button', { name: 'Pick rocket' }))
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Icons has unsaved changes on Sidebar. Save them before you leave?')).toBeInTheDocument()
  })
})

describe('Settings → Icons, the style', () => {
  it('saves a style at once and says so', async () => {
    answer()
    api.updateSystemConfigKey.mockResolvedValue({})
    renderSection()
    fireEvent.click(await screen.findByTestId('icon-style-core-line-red'))
    expect(api.updateSystemConfigKey).toHaveBeenCalledWith('active_icon_style', 'core-line-red')
    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(screen.getByTestId('icon-style-core-line-red')).toHaveAttribute('aria-pressed', 'true')
    expect(saveBar()).toBeNull()
  })

  it('puts the style in use back and says why when the save is refused', async () => {
    answer()
    api.updateSystemConfigKey.mockRejectedValue(refusal(403, 'Only the operator can change this.'))
    renderSection()
    fireEvent.click(await screen.findByTestId('icon-style-core-line-red'))
    expect(await screen.findByRole('alert')).toHaveTextContent('Only the operator can change this.')
    expect(screen.getByTestId('icon-style-core-line-blue')).toHaveAttribute('aria-pressed', 'true')
  })
})

describe('Settings → Icons, choosing while a save is out', () => {
  it('keeps an icon chosen during the save, unsaved, and clears only what was sent', async () => {
    answer()
    let finish: () => void = () => undefined
    api.updateSystemConfigKey.mockReturnValue(new Promise((resolve) => { finish = () => resolve({}) }))
    renderSection()
    fireEvent.click((await place('nav_chat')).getByRole('button', { name: 'Pick rocket' }))
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    fireEvent.click((await place('nav_team')).getByRole('button', { name: 'Pick rocket' }))
    await act(async () => { finish() })
    expect(api.updateSystemConfigKey).toHaveBeenCalledWith('system_icon_mappings', expect.not.objectContaining({ nav_team: 'rocket' }))
    expect((await place('nav_team')).getByTestId('picker-value')).toHaveTextContent('rocket')
    expect(saveBar()).not.toBeNull()
  })

  it('every preview icon in ICON_STYLES resolves to an existing SVG asset (#1825)', () => {
    const publicIcons = path.resolve(process.cwd(), 'public/assets/icons')
    for (const style of ICON_STYLES) {
      const dir = style.id === 'default' ? publicIcons : path.join(publicIcons, style.id)
      for (const name of style.preview) {
        expect(existsSync(path.join(dir, `${name}.svg`)), `${style.id}/${name}.svg`).toBe(true)
      }
    }
  })
})
