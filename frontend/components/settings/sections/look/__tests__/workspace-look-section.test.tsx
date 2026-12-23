/**
 * PRD-301 §4.3, §4.7, D29 (US-302, US-304) — the look part of Settings → Workspace → Appearance.
 *
 * - An owner or admin picks a preset, locks a group and saves: one PUT /api/themes/studio-look/workspace with the
 *   full look and the locks; plain Studio with a lock is saved as no look.
 * - Reset to preset goes back to the preset as it ships.
 * - Density and motion say they are the workspace default, and carry no lock.
 * - An editor or viewer reads every value and every lock as words: no preset to pick, no switch, no reset, no Save
 *   bar, and no write. The same when the server says the person may not manage the workspace.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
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
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => '/settings/workspace-appearance' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/ui/slider', () => ({ Slider: () => null }))

import type { WorkspaceRole } from '@/components/shared/page/manager-rule'
import { PLAIN_LOOK, lookState } from '@/lib/studio-look/__tests__/look-fixture'
import { settingsAccessOf, settingsSection } from '@/lib/settings/sections'
import type { SettingsPerson } from '@/lib/settings/sections'
import { WorkspaceAppearanceSection } from '../../appearance/workspace-appearance-section'
import { group, openAllCards, pickPreset, pressSave, renderSection, saveBar, serveLook } from './look-world'

/** Whether the shell opens the workspace's Appearance read-only for this role (PRD-293 §4.1, D29). */
function readOnlyFor(role: WorkspaceRole): boolean {
  const person: SettingsPerson = {
    role, isOperator: false,
    edition: { billing: true, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false },
    hosted: { cloudSyncOn: false },
  }
  return settingsAccessOf(settingsSection('workspace-appearance'), person) === 'read'
}

async function ready() {
  const editor = await screen.findByTestId('look-editor-workspace')
  openAllCards()
  return editor
}

function lockSwitch(name: 'colours' | 'fonts' | 'shape') {
  return within(screen.getByTestId(`look-lock-${name}`)).getByRole('switch')
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('an owner or admin changes the workspace look', () => {
  it.each(['owner', 'admin'] as const)('%s: picks a preset, locks colours and saves the full look with the locks', async (role) => {
    expect(readOnlyFor(role)).toBe(false)
    serveLook(api, lookState({ mayManage: true }))
    renderSection(WorkspaceAppearanceSection, readOnlyFor(role))
    await ready()
    pickPreset('Plain')
    fireEvent.click(lockSwitch('colours'))
    expect(saveBar()).toBeInTheDocument()
    await pressSave()
    expect(api.putWorkspaceStudioLook).toHaveBeenCalledWith({ look: PLAIN_LOOK, locks: { colours: true, fonts: false, shape: false } })
    expect(api.putMyStudioLook).not.toHaveBeenCalled()
  })

  it('a lock alone on plain Studio is saved as no look', async () => {
    serveLook(api, lookState({ mayManage: true }))
    renderSection(WorkspaceAppearanceSection)
    await ready()
    fireEvent.click(lockSwitch('fonts'))
    expect(group('fonts').getByText('Unsaved')).toBeInTheDocument()
    await pressSave()
    expect(api.putWorkspaceStudioLook).toHaveBeenCalledWith({ look: null, locks: { colours: false, fonts: true, shape: false } })
  })

  it('Reset to preset goes back to the preset as it ships', async () => {
    serveLook(api, lookState({ mayManage: true, workspaceLook: { ...PLAIN_LOOK, density: 'roomy' } }))
    renderSection(WorkspaceAppearanceSection)
    await ready()
    expect(screen.getByTestId('look-edited')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Reset to preset' }))
    expect(screen.queryByTestId('look-edited')).toBeNull()
    await pressSave()
    expect(api.putWorkspaceStudioLook).toHaveBeenCalledWith({ look: PLAIN_LOOK, locks: { colours: false, fonts: false, shape: false } })
  })

  it('Density and motion are the workspace default, with no lock', async () => {
    serveLook(api, lookState({ mayManage: true }))
    renderSection(WorkspaceAppearanceSection)
    await ready()
    expect(group('density').getByText('The workspace default. Each member may still change their own.')).toBeInTheDocument()
    expect(screen.queryByTestId('look-lock-density')).toBeNull()
    expect(screen.getByTestId('look-lock-shape')).toBeInTheDocument()
  })
})

describe('everyone else reads it (D29)', () => {
  it.each(['editor', 'viewer'] as const)('%s: every value and lock as words, nothing to pick or save', async (role) => {
    expect(readOnlyFor(role)).toBe(true)
    serveLook(api, lookState({ workspaceLook: PLAIN_LOOK, locks: { shape: true } }))
    renderSection(WorkspaceAppearanceSection, readOnlyFor(role))
    await ready()
    expect(screen.queryAllByRole('switch')).toHaveLength(0)
    expect(screen.getByTestId('look-lock-shape')).toHaveTextContent('Locked')
    expect(screen.queryAllByRole('textbox')).toHaveLength(0)
    expect(screen.queryAllByRole('combobox')).toHaveLength(0)
    expect(screen.queryByRole('button', { name: 'Reset to preset' })).toBeNull()
    within(screen.getByTestId('look-presets')).getAllByTestId('preset-card').forEach((card) => expect(card).toBeDisabled())
    expect(group('colours').getByTestId('look-colour-light-accent')).toHaveTextContent(PLAIN_LOOK.colours!.light.accent)
    expect(saveBar()).toBeNull()
    expect(api.putWorkspaceStudioLook).not.toHaveBeenCalled()
  })

  it('a person the server says may not manage it reads it too, whatever the list says', async () => {
    serveLook(api, lookState({ mayManage: false }))
    renderSection(WorkspaceAppearanceSection, false)
    await ready()
    expect(screen.queryAllByRole('switch')).toHaveLength(0)
    expect(screen.queryByRole('button', { name: 'Reset to preset' })).toBeNull()
  })
})
