/**
 * PRD-291 US-103, US-108 — the Tools tab mounts the picker on the agent's own record, a tick goes to the
 * settings draft (`updateToolIds`) and to no route, and a viewer cannot tick. PRD-315 6.4: the lists of what the
 * agent could have start closed, with Open all and Close all, kept in this browser.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  updateToolIds: vi.fn(),
  setField: vi.fn(),
  assigned: [4] as number[],
  dirtyFields: [] as string[],
  modules: [] as string[],
  telemetryDatasources: [] as string[],
  picker: vi.fn(),
  modulesRows: [] as Array<{ id: string; name: string; description: string; state: string }>,
  datasourceRows: [] as Array<Record<string, unknown>>,
  api: { get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn() },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: world.api }))
vi.mock('../agent-connectors-mcp-section', () => ({
  AgentConnectorsMcpSection: () => null,
}))
vi.mock('@/hooks/use-modules', () => ({
  useModulesCatalog: () => ({ data: { modules: world.modulesRows }, isLoading: false, isError: false }),
  useModules: () => ({ data: world.modulesRows, isLoading: false, isError: false }),
}))
vi.mock('@/hooks/use-telemetry-datasources-catalog', () => ({
  useTelemetryDatasourcesCatalog: () => ({
    data: world.datasourceRows,
    canManage: true,
    isLoading: false,
    isError: false,
  }),
}))
vi.mock('../../../agent-page-context', () => ({
  useAgentPage: () => ({
    canEdit: world.canEdit,
    agent: { is_system_agent: false, raw: { tools: [{ id: 4, name: 'GMAIL', connected: true }] } },
  }),
}))
vi.mock('../../../draft/settings-draft', () => ({
  useSettingsDraft: () => ({
    form: {
      assigned_tools: world.assigned,
      modules: world.modules,
      telemetry_datasources: world.telemetryDatasources,
    },
    saved: { assigned_tools: [4], modules: [], telemetry_datasources: [] },
    dirtyFields: world.dirtyFields,
    setField: world.setField,
    updateToolIds: world.updateToolIds,
    setAppAccessMode: vi.fn(),
  }),
}))
vi.mock('@/components/agents/tools-picker/agent-tools-picker', () => ({
  AgentToolsPicker: (props: {
    selectedIds: readonly number[]; onChange: (u: (ids: readonly number[]) => number[]) => void
    agentTools: readonly unknown[]; readOnly?: boolean; wide?: boolean
    fold: { savedIds: readonly number[]; opening: { open: boolean; onOpenChange: (open: boolean) => void } }
  }) => {
    world.picker(props)
    return (
      <input
        type="checkbox" aria-label="Gmail" checked={props.selectedIds.includes(4)} disabled={props.readOnly}
        onChange={() => props.onChange((ids) => [...ids, 9])}
      />
    )
  },
}))

import { READABLE_CLASS } from '@/components/shared/page/columns'
import ToolsTab from '../../tools-tab'

beforeEach(() => {
  window.localStorage.clear()
  world.canEdit = true
  world.assigned = [4]
  world.dirtyFields = []
  world.modulesRows = []
  world.datasourceRows = []
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('ToolsTab', () => {
  it('gives the picker the form ids and the agent record tools', () => {
    render(<ToolsTab />)
    const props = world.picker.mock.calls[0][0]
    expect(props.selectedIds).toEqual([4])
    expect(props.agentTools).toEqual([{ id: 4, name: 'GMAIL', connected: true }])
    expect(props.readOnly).toBe(false)
  })

  it('sends a tick to updateToolIds and calls no route', () => {
    render(<ToolsTab />)
    fireEvent.click(screen.getByLabelText('Gmail'))
    expect(world.updateToolIds).toHaveBeenCalledTimes(1)
    const update = world.updateToolIds.mock.calls[0][0] as (ids: number[]) => number[]
    expect(update([4])).toEqual([4, 9])
    for (const call of Object.values(world.api)) expect(call).not.toHaveBeenCalled()
  })

  // What a read-only picker does with a click is proved on the picker itself
  // (tools-picker/__tests__/agent-tools-picker-readonly.test.tsx); the stand-in here cannot prove it.
  it('reads only for a viewer: the picker is told to be read-only', () => {
    world.canEdit = false
    render(<ToolsTab />)
    expect(world.picker.mock.calls[0][0].readOnly).toBe(true)
    expect(screen.getByLabelText('Gmail')).toBeDisabled()
    expect(world.updateToolIds).not.toHaveBeenCalled()
  })

  // PRD-291 §4.9a (US-405): the apps fill the tab's width as tiles (the picker's `wide`, proved in
  // tools-picker/__tests__/agent-tools-picker-tiles.test.tsx); the tab has no side column; its hint is held to
  // the readable measure.
  it('asks the picker for tiles that fill the width, draws no side column, and holds the hint to a readable width', () => {
    render(<ToolsTab />)
    expect(world.picker.mock.calls[0][0].wide).toBe(true)
    expect(screen.queryByTestId('tab-columns')).toBeNull()
    expect(screen.queryByTestId('tab-side')).toBeNull()
    expect(screen.getByTestId('tools-hint')).toHaveClass(READABLE_CLASS)
  })
})

describe('ToolsTab, the cards that open and close (PRD-315 6.4)', () => {
  const lastPicker = () => world.picker.mock.calls[world.picker.mock.calls.length - 1][0]
  const moduleBox = () => screen.getByTestId('agent-module-acme.a')

  beforeEach(() => {
    world.modulesRows = [{ id: 'acme.a', name: 'Alpha', description: '', state: 'on' }]
  })

  it('starts them closed, and tells the picker what the agent had at the last save', () => {
    render(<ToolsTab />)
    expect(lastPicker().fold.savedIds).toEqual([4])
    expect(lastPicker().fold.opening.open).toBe(false)
    expect(moduleBox()).not.toBeVisible()
  })

  it('opens and closes all of them at once, and remembers it in this browser', () => {
    render(<ToolsTab />)
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    expect(lastPicker().fold.opening.open).toBe(true)
    expect(moduleBox()).toBeVisible()
    cleanup()
    render(<ToolsTab />)
    expect(moduleBox()).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    expect(lastPicker().fold.opening.open).toBe(false)
    expect(moduleBox()).not.toBeVisible()
  })

  it('a tick in an opened card still goes to the settings draft', () => {
    render(<ToolsTab />)
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'Alpha' }))
    expect(world.setField).toHaveBeenCalledWith('modules', ['acme.a'])
  })

  it('says Unsaved on the card whose choice waits for Save', () => {
    world.dirtyFields = ['modules']
    render(<ToolsTab />)
    expect(screen.getAllByTestId('unsaved-chip')).toHaveLength(1)
    expect(screen.getByTestId('agent-modules-section')).toContainElement(screen.getByTestId('unsaved-chip'))
  })
})
