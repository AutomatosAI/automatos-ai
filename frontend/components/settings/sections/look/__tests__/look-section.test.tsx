/**
 * PRD-301 §4.3, §4.5, §4.7 (US-301 to US-304) — the look part of Settings → You → Appearance: the person's look over
 * the workspace's.
 *
 * - Save sends only what differs from the workspace look (D14).
 * - A group the workspace locked is drawn read-only, "Set by your workspace", with no control.
 * - While the check finds a pair that does not read, Save is off and says why; the failing pair shows its ratio,
 *   and Fix puts the colour the check offers in its place.
 * - A preset picked is "Based on" it and not Edited; a change after marks it Edited; Reset goes back.
 * - A 422 shows its errors at their field.
 * - Under an installed theme: a note that links to Make it yours, and no editor.
 *
 * The derivation, the check and the paint are stood in (another story's modules).
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getStudioLook: vi.fn(), putMyStudioLook: vi.fn(), putWorkspaceStudioLook: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
const checks = vi.hoisted(() => ({ answer: (() => []) as (colours: unknown) => unknown[], fix: '#0a0a0a' }))
vi.mock('@/lib/studio-look/check', () => ({
  checkStudioColours: (colours: unknown) => checks.answer(colours),
  readableFix: () => checks.fix,
}))
vi.mock('@/lib/studio-look/tokens', async () => {
  const fixture = await import('@/lib/studio-look/__tests__/look-fixture')
  return { STUDIO_OWN_COLOURS: fixture.OWN_COLOURS, deriveStudioTokens: fixture.fakeTokens }
})
vi.mock('@/lib/studio-look/paint', async () => (await import('./look-world')).fakePaint)
vi.mock('@/lib/studio-look/fonts', async () => (await import('./look-world')).fakeWebFonts)
const world = vi.hoisted(() => ({ style: 'studio' as string }))
// No workspace is open, so the page's theme part reads nothing and stays loading: these tests are the look's.
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: null }), useWorkspaceOptional: () => null }))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ style: world.style }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => '/settings/appearance' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/ui/slider', () => ({ Slider: () => null }))

import { PLAIN_LOOK, lookState } from '@/lib/studio-look/__tests__/look-fixture'
import type { StudioColours, StudioLookError } from '@/lib/studio-look/contract'
import { AppearanceSection } from '../../appearance/appearance-section'
import { group, lookRefusal, openAllCards, pickPreset, pressSave, renderSection, saveBar, serveLook } from './look-world'

const FAILING_TEXT = '#999999'

function textFails(colours: StudioColours): StudioLookError[] {
  if (colours.light.text !== FAILING_TEXT) return []
  return [{
    code: 'contrast', path: 'colours.light.text', message: 'Text on background does not read.',
    pair: { foreground: FAILING_TEXT, background: colours.light.background, ratio: 2.8, needed: 4.5 },
  }]
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
  checks.answer = () => []
  world.style = 'studio'
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

async function ready() {
  const editor = await screen.findByTestId('look-editor-mine')
  openAllCards()
  return editor
}

function typeHex(label: string, value: string) {
  fireEvent.change(screen.getByRole('textbox', { name: label }), { target: { value } })
}

describe('the own look saves only what the person changed', () => {
  it('sends the changed density alone, over the workspace look', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    expect(saveBar()).toBeNull()
    fireEvent.click(group('density').getByRole('radio', { name: 'Compact' }))
    expect(saveBar()).toHaveTextContent('on Density and motion')
    await pressSave()
    expect(api.putMyStudioLook).toHaveBeenCalledWith({ fields: { density: 'compact' }, saved: [] })
    expect(api.putWorkspaceStudioLook).not.toHaveBeenCalled()
  })

  it('a colour changed sends all ten colours as one group', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    typeHex('Border hex, Light', '#cccccc')
    await pressSave()
    const sent = api.putMyStudioLook.mock.calls[0][0]
    expect(Object.keys(sent.fields)).toEqual(['colours'])
    expect(sent.fields.colours.light).toEqual({ ...PLAIN_LOOK.colours!.light, border: '#cccccc' })
    expect(sent.fields.colours.dark).toEqual(PLAIN_LOOK.colours!.dark)
  })
})

describe('a hex typed one character at a time', () => {
  it('is kept as typed on the way, and six digits set the colour', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    const wanted = '#1a2b3c'
    for (let length = 1; length <= wanted.length; length += 1) {
      typeHex('Border hex, Light', wanted.slice(0, length))
      expect(screen.getByRole('textbox', { name: 'Border hex, Light' })).toHaveValue(wanted.slice(0, length))
    }
    await pressSave()
    expect(api.putMyStudioLook.mock.calls[0][0].fields.colours.light.border).toBe(wanted)
  })
})

describe('a group the workspace locked', () => {
  it('is read-only, says so, and has no control', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK, locks: { colours: true } }))
    renderSection(AppearanceSection)
    await ready()
    const colours = group('colours')
    expect(colours.getByText('Set by your workspace')).toBeInTheDocument()
    expect(colours.queryAllByRole('textbox')).toHaveLength(0)
    expect(colours.queryByRole('button', { name: /Make/ })).toBeNull()
    expect(colours.getByTestId('look-colour-light-accent')).toHaveTextContent(PLAIN_LOOK.colours!.light.accent)
    expect(group('fonts').queryByText('Set by your workspace')).toBeNull()
    expect(group('fonts').getAllByRole('combobox').length).toBeGreaterThan(0)
  })
})

describe('never unreadable (§4.5)', () => {
  it('turns Save off with the reason while a pair fails, and Fix puts the readable colour in', async () => {
    checks.answer = (colours) => textFails(colours as StudioColours)
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    typeHex('Text hex, Light', FAILING_TEXT)
    const failing = group('colours').getByTestId('look-pair-failing')
    expect(failing).toHaveTextContent('Text on background does not read.')
    expect(failing).toHaveTextContent('2.8:1, needs 4.5:1')
    expect(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })).toBeDisabled()
    expect(saveBar()).toHaveTextContent('Save is off until every colour pair reads')

    fireEvent.click(within(failing).getByRole('button', { name: 'Fix text colour, Light' }))
    expect(screen.getByRole('textbox', { name: 'Text hex, Light' })).toHaveValue(checks.fix)
    expect(group('colours').queryByTestId('look-pair-failing')).toBeNull()
    expect(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })).toBeEnabled()
  })

  it('shows the server’s refusal at its field', async () => {
    const refused: StudioLookError = { code: 'contrast', path: 'colours.light.border', message: 'Border on background is not seen.' }
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }), lookRefusal([refused]))
    renderSection(AppearanceSection)
    await ready()
    typeHex('Border hex, Light', '#fafafa')
    await pressSave()
    await waitFor(() => expect(group('colours').getByTestId('look-colour-light-border')).toHaveTextContent('Border on background is not seen.'))
    expect(saveBar()).toHaveTextContent('Your look was not saved: This look does not read.')
  })
})

describe('presets, Based on and Edited', () => {
  it('a preset picked is Based on it and not Edited; a change marks it Edited; Reset goes back', async () => {
    serveLook(api, lookState())
    renderSection(AppearanceSection)
    await ready()
    expect(screen.getByTestId('look-based-on')).toHaveTextContent('Based on Studio')
    expect(screen.getByTestId('look-reset')).toBeDisabled()

    pickPreset('Plain')
    expect(screen.getByTestId('look-based-on')).toHaveTextContent('Based on Plain')
    expect(screen.queryByTestId('look-edited')).toBeNull()

    fireEvent.change(group('shape').getByRole('spinbutton'), { target: { value: '15' } })
    expect(screen.getByTestId('look-edited')).toHaveTextContent('Edited')

    fireEvent.click(screen.getByTestId('look-reset'))
    expect(screen.getByTestId('look-based-on')).toHaveTextContent('Based on Studio')
    expect(saveBar()).toBeNull()
  })

  it('the first card is the Workspace look', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    const first = within(screen.getByTestId('look-presets')).getAllByTestId('preset-card')[0]
    expect(first).toHaveTextContent('Workspace look')
    expect(first).toHaveAttribute('aria-pressed', 'true')
  })
})

describe('the live preview (US-303)', () => {
  it('paints the draft in a Studio region, and Dark adds the dark class', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    const region = screen.getByTestId('look-preview-region')
    expect(region).toHaveClass('studio')
    expect(region).not.toHaveClass('dark')
    expect(region.style.getPropertyValue('--radius')).toBe(`${PLAIN_LOOK.shape.radius}px`)
    expect(region).toHaveAttribute('data-look-motion', 'full')
    expect(region).toHaveAttribute('data-look-preview')
    expect(region).toHaveAttribute('data-look-heading-case', PLAIN_LOOK.fonts.headingCase)

    fireEvent.change(group('shape').getByRole('spinbutton'), { target: { value: '20' } })
    expect(region.style.getPropertyValue('--radius')).toBe('20px')
    fireEvent.click(within(screen.getByTestId('look-preview-tone')).getByRole('radio', { name: 'Dark' }))
    expect(screen.getByTestId('look-preview-region')).toHaveClass('studio', 'dark')
  })

  it('shows the tone being edited: the Colours switch and the preview switch are one', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK }))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(within(screen.getByTestId('look-colours-tone')).getByRole('radio', { name: 'Dark' }))
    expect(screen.getByTestId('look-preview-region')).toHaveClass('dark')
    expect(within(screen.getByTestId('look-preview-tone')).getByRole('radio', { name: 'Dark' })).toBeChecked()
    fireEvent.click(within(screen.getByTestId('look-preview-tone')).getByRole('radio', { name: 'Light' }))
    expect(screen.getByTestId('look-preview-region')).not.toHaveClass('dark')
    expect(within(screen.getByTestId('look-colours-tone')).getByRole('radio', { name: 'Light' })).toBeChecked()
  })
})

describe('under an installed theme', () => {
  it('says the theme has its own looks, links to Make it yours, and draws no editor', async () => {
    world.style = 'theme:install:11111111-1111-4111-8111-111111111111'
    serveLook(api, lookState())
    renderSection(AppearanceSection)
    const note = await screen.findByTestId('look-theme-note')
    expect(within(note).getByRole('link', { name: 'Make it yours' })).toHaveAttribute('href', '/looks')
    expect(screen.queryByTestId('look-editor-mine')).toBeNull()
    await act(async () => undefined)
    expect(api.getStudioLook).not.toHaveBeenCalled()
  })
})
