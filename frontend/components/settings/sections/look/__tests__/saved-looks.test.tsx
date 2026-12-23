/**
 * PRD-301 §4.8 (US-304) — named looks in a person's own Appearance.
 *
 * - *Save as…* stores the look as the person sees it now, in full, in `saved`, and sends their fields as the
 *   server has them: the unsaved draft is not saved by it. With 100 saved it says the list is full.
 * - Apply puts a saved look in the draft, but a group the workspace locked stays the workspace's, with a note;
 *   Save then sends it as the person's fields.
 * - Rename stores the new name at once; Delete asks first, and Cancel stores nothing. A refused delete keeps the
 *   question open.
 * - Workspace look has neither.
 *
 * The derivation, the check and the paint are stood in (another story's modules).
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getStudioLook: vi.fn(), putMyStudioLook: vi.fn(), putWorkspaceStudioLook: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/studio-look/check', () => ({ checkStudioColours: () => [], readableFix: () => '#000000' }))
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

import { PLAIN_LOOK, STUDIO_LOOK, lookState } from '@/lib/studio-look/__tests__/look-fixture'
import type { SavedStudioLook, StudioLook } from '@/lib/studio-look/contract'
import { MAX_SAVED_LOOKS } from '@/lib/studio-look/saved-looks'
import { AppearanceSection } from '../../appearance/appearance-section'
import { WorkspaceAppearanceSection } from '../../appearance/workspace-appearance-section'
import { group, openAllCards, pickPreset, pressSave, renderSection, saveBar, serveLook } from './look-world'

const WARM_COLOURS = {
  light: { accent: '#b45309', background: '#fffbeb', surface: '#fef3c7', text: '#1c1917', border: '#e7d8b0' },
  dark: { accent: '#f59e0b', background: '#1c1408', surface: '#271c0c', text: '#fef3c7', border: '#4a3a1c' },
}
const WARM_LOOK: StudioLook = {
  ...STUDIO_LOOK,
  colours: { ...WARM_COLOURS, tokens: { light: { '--background': '#fffbeb' }, dark: { '--background': '#1c1408' } } },
  shape: { radius: 14, borderWidth: 2, shadow: 'none' },
  density: 'roomy',
}
const WARM: SavedStudioLook = { id: 'warm-aaaaaa', name: 'Warm', look: WARM_LOOK }
const COOL: SavedStudioLook = { id: 'cool-bbbbbb', name: 'Cool', look: PLAIN_LOOK }

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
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

async function click(element: HTMLElement) {
  await act(async () => { fireEvent.click(element) })
}

describe('Save as…', () => {
  it('sends the full look in saved and leaves the person’s fields as the server has them', async () => {
    serveLook(api, lookState({ fields: { density: 'compact' }, saved: [WARM] }))
    renderSection(AppearanceSection)
    await ready()
    pickPreset('Plain')
    fireEvent.click(screen.getByTestId('look-save-as'))
    const dialog = within(await screen.findByTestId('look-save-as-dialog'))
    fireEvent.change(dialog.getByRole('textbox', { name: 'Name' }), { target: { value: '  Calm blue ' } })
    await click(dialog.getByRole('button', { name: 'Save look' }))
    await waitFor(() => expect(api.putMyStudioLook).toHaveBeenCalledTimes(1))
    expect(api.putMyStudioLook).toHaveBeenCalledWith({
      fields: { density: 'compact' },
      saved: [WARM, { id: expect.stringMatching(/^calm-blue-[a-z0-9]{6}$/), name: 'Calm blue', look: PLAIN_LOOK }],
    })
    expect(saveBar()).not.toBeNull()
  })

  it(`says the list is full at ${MAX_SAVED_LOOKS} and saves nothing`, async () => {
    const many = Array.from({ length: MAX_SAVED_LOOKS }, (_, index) => ({ ...WARM, id: `warm-${index}`, name: `Warm ${index}` }))
    serveLook(api, lookState({ saved: many }))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(screen.getByTestId('look-save-as'))
    const dialog = within(await screen.findByTestId('look-save-as-dialog'))
    expect(dialog.getByTestId('saved-looks-full')).toHaveTextContent(`You have ${MAX_SAVED_LOOKS} saved looks`)
    expect(dialog.getByRole('button', { name: 'Save look' })).toBeDisabled()
    expect(api.putMyStudioLook).not.toHaveBeenCalled()
  })
})

describe('applying a saved look', () => {
  it('takes only the groups the workspace has not locked, says so, and Save sends them as the person’s fields', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK, locks: { colours: true }, saved: [WARM] }))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(screen.getByRole('button', { name: 'Apply Warm' }))
    expect(screen.getByTestId('saved-look-locked-note')).toHaveTextContent('Colours stayed as your workspace set them: they are locked.')
    expect(group('colours').getByTestId('look-colour-light-accent')).toHaveTextContent(PLAIN_LOOK.colours!.light.accent)
    expect(api.putMyStudioLook).not.toHaveBeenCalled()
    await pressSave()
    const sent = api.putMyStudioLook.mock.calls[0][0]
    expect(sent.fields.colours).toBeUndefined()
    expect(sent.fields.density).toBe('roomy')
    expect(sent.fields.shape).toMatchObject({ radius: 14, borderWidth: 2 })
    expect(sent.fields.fonts).toMatchObject({ heading: STUDIO_LOOK.fonts.heading })
    expect(sent.saved).toEqual([WARM])
  })

  it('takes every group when none is locked, with no note', async () => {
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK, saved: [WARM] }))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(screen.getByRole('button', { name: 'Apply Warm' }))
    expect(screen.queryByTestId('saved-look-locked-note')).toBeNull()
    await pressSave()
    expect(api.putMyStudioLook.mock.calls[0][0].fields.colours).toMatchObject(WARM_COLOURS)
  })
})

describe('renaming and deleting a saved look', () => {
  it('Rename stores the new name at once', async () => {
    serveLook(api, lookState({ fields: { density: 'compact' }, saved: [WARM, COOL] }))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(screen.getByRole('button', { name: 'Rename Cool' }))
    const dialog = within(await screen.findByTestId('saved-look-rename-dialog'))
    const field = dialog.getByRole('textbox', { name: 'Name' })
    expect(field).toHaveValue('Cool')
    fireEvent.change(field, { target: { value: 'Cold' } })
    await click(dialog.getByRole('button', { name: 'Rename' }))
    await waitFor(() => expect(api.putMyStudioLook).toHaveBeenCalledTimes(1))
    expect(api.putMyStudioLook).toHaveBeenCalledWith({ fields: { density: 'compact' }, saved: [WARM, { ...COOL, name: 'Cold' }] })
  })

  it('Delete asks first: Cancel stores nothing, Delete stores the list without it', async () => {
    serveLook(api, lookState({ saved: [WARM, COOL] }))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(screen.getByRole('button', { name: 'Delete Warm' }))
    let dialog = within(await screen.findByTestId('saved-look-delete-dialog'))
    expect(dialog.getByText('Delete Warm?')).toBeInTheDocument()
    expect(api.putMyStudioLook).not.toHaveBeenCalled()
    await click(dialog.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('saved-look-delete-dialog')).toBeNull())
    expect(api.putMyStudioLook).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'Delete Warm' }))
    dialog = within(await screen.findByTestId('saved-look-delete-dialog'))
    await click(dialog.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(api.putMyStudioLook).toHaveBeenCalledTimes(1))
    expect(api.putMyStudioLook).toHaveBeenCalledWith({ fields: {}, saved: [COOL] })
    await waitFor(() => expect(screen.queryByTestId('saved-look-delete-dialog')).toBeNull())
  })

  it('a refused delete keeps the question open and says why in it', async () => {
    serveLook(api, lookState({ saved: [WARM, COOL] }))
    api.putMyStudioLook.mockRejectedValue(new Error('down'))
    renderSection(AppearanceSection)
    await ready()
    fireEvent.click(screen.getByRole('button', { name: 'Delete Warm' }))
    const dialog = within(await screen.findByTestId('saved-look-delete-dialog'))
    await click(dialog.getByRole('button', { name: 'Delete' }))
    expect(await dialog.findByRole('alert')).toHaveTextContent('Your saved looks were not changed.')
    expect(dialog.getByRole('button', { name: 'Delete' })).toBeEnabled()
  })
})

describe('where saved looks are not', () => {
  it('a reader sees the saved looks and can change none', async () => {
    serveLook(api, lookState({ saved: [WARM] }))
    renderSection(AppearanceSection, true)
    await ready()
    expect(within(screen.getByTestId('look-saved')).getByText('Warm')).toBeInTheDocument()
    expect(screen.queryByTestId('look-save-as')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Apply Warm' })).toBeNull()
  })

  it('Workspace look has no Save as… and no saved looks', async () => {
    serveLook(api, lookState({ mayManage: true, saved: [WARM] }))
    renderSection(WorkspaceAppearanceSection)
    await screen.findByTestId('look-editor-workspace')
    openAllCards()
    expect(screen.queryByTestId('look-save-as')).toBeNull()
    expect(screen.queryByTestId('look-saved')).toBeNull()
  })
})
