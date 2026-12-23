/**
 * PRD-297 §5.1 (US-101) — AgentModulesSection lists active modules, lets managers toggle up to 10,
 * hides off modules unless already selected (where they can only be removed), and stays read-only for viewers.
 */
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({
  rows: [] as Array<{ id: string; name: string; description: string; state: string }>,
  agentMaxModules: undefined as number | undefined,
  isLoading: false,
  isError: false,
}))

vi.mock('@/hooks/use-modules', () => ({
  useModulesCatalog: () => ({
    data: { modules: state.rows, agentMaxModules: state.agentMaxModules },
    isLoading: state.isLoading,
    isError: state.isError,
  }),
}))

import { AgentModulesSection } from '../agent-modules-section'
import {
  MODULES_AUTO_NOTE,
  MODULES_EMPTY,
  MODULES_LIMIT,
  MODULES_LIMIT_NOTE,
  MODULES_LOAD_ERROR,
  MODULES_OFF_BADGE,
  MODULES_UNAVAILABLE_BADGE,
  modulesLimitNote,
} from '../tools-copy'

/** Open, so its rows can be read and pressed. */
const OPEN = { open: true, onOpenChange: () => undefined }
const CLOSED = { open: false, onOpenChange: () => undefined }

beforeEach(() => {
  state.rows = [
    { id: 'automatos.war-room', name: 'War Room', description: 'Incident diagnosis room', state: 'on' },
    { id: 'automatos.signals', name: 'Signals', description: 'Signal intake', state: 'off' },
    { id: 'automatos.executor', name: 'Executor', description: 'GitOps executor', state: 'not_allowed' },
  ]
  state.agentMaxModules = undefined
  state.isLoading = false
  state.isError = false
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('AgentModulesSection', () => {
  it('offers only modules that are on and lets a manager toggle them', () => {
    const onChange = vi.fn()
    render(<AgentModulesSection opening={OPEN} selectedIds={[]} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-module-automatos.war-room')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-module-automatos.signals')).toBeNull()
    expect(screen.queryByTestId('agent-module-automatos.executor')).toBeNull()

    fireEvent.click(screen.getByRole('checkbox', { name: 'War Room' }))
    expect(onChange).toHaveBeenCalledWith(['automatos.war-room'])
  })

  it('lets a manager remove a previously saved module that is now switched off', () => {
    const onChange = vi.fn()
    render(<AgentModulesSection opening={OPEN} selectedIds={['automatos.signals']} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-module-automatos.signals')).toBeInTheDocument()
    expect(screen.getByText(MODULES_OFF_BADGE)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('checkbox', { name: 'Signals' }))
    expect(onChange).toHaveBeenCalledWith([])
  })

  it('stays read-only for a viewer without agents:update', () => {
    const onChange = vi.fn()
    render(<AgentModulesSection opening={OPEN} selectedIds={['automatos.war-room']} onChange={onChange} readOnly />)
    expect(screen.getByRole('checkbox', { name: 'War Room' })).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox', { name: 'War Room' }))
    expect(onChange).not.toHaveBeenCalled()
  })

  it('enforces the 10-module cap and shows the limit note', () => {
    const ids = Array.from({ length: MODULES_LIMIT }, (_, i) => `acme.mod-${i}`)
    state.rows = [
      ...ids.map((id) => ({ id, name: id, description: '', state: 'on' })),
      { id: 'acme.mod-extra', name: 'Extra', description: '', state: 'on' },
    ]
    const onChange = vi.fn()
    render(<AgentModulesSection opening={OPEN} selectedIds={ids} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-modules-limit-note')).toHaveTextContent(MODULES_LIMIT_NOTE)
    expect(screen.getByRole('checkbox', { name: 'Extra' })).toBeDisabled()
  })

  it('shows the empty message when no modules are on and shows the Auto note for Auto', () => {
    state.rows = []
    render(<AgentModulesSection opening={OPEN} selectedIds={[]} onChange={vi.fn()} readOnly={false} isAuto />)
    expect(screen.getByTestId('agent-modules-empty')).toHaveTextContent(MODULES_EMPTY)
    expect(screen.getByTestId('agent-modules-auto-note')).toHaveTextContent(MODULES_AUTO_NOTE)
  })

  it('badges not_allowed saved modules as Unavailable instead of Switched off and keeps them removable', () => {
    const onChange = vi.fn()
    render(<AgentModulesSection opening={OPEN} selectedIds={['automatos.executor']} onChange={onChange} readOnly={false} />)
    expect(screen.getByText(MODULES_UNAVAILABLE_BADGE)).toBeInTheDocument()
    expect(screen.queryByText(MODULES_OFF_BADGE)).toBeNull()
    fireEvent.click(screen.getByRole('checkbox', { name: 'Executor' }))
    expect(onChange).toHaveBeenCalledWith([])
  })

  it('uses the server-configured agentMaxModules limit for toggle guards and limit note', () => {
    state.agentMaxModules = 2
    state.rows = [
      { id: 'acme.a', name: 'Alpha', description: '', state: 'on' },
      { id: 'acme.b', name: 'Beta', description: '', state: 'on' },
      { id: 'acme.c', name: 'Gamma', description: '', state: 'on' },
    ]
    render(<AgentModulesSection opening={OPEN} selectedIds={['acme.a', 'acme.b']} onChange={vi.fn()} readOnly={false} />)
    expect(screen.getByTestId('agent-modules-limit-note')).toHaveTextContent(modulesLimitNote(2))
    expect(screen.getByRole('checkbox', { name: 'Gamma' })).toBeDisabled()
  })

  // PRD-315 6.4: closed, the card says what is on, and keeps its rows.
  it('says in a line how many modules are on and which while it is closed, and that a change waits for Save', () => {
    state.rows = [...state.rows, { id: 'acme.a', name: 'Alpha', description: '', state: 'on' }]
    render(<AgentModulesSection opening={CLOSED} unsaved selectedIds={['acme.a']} onChange={vi.fn()} readOnly={false} />)
    const card = screen.getByTestId('agent-modules-section')
    expect(within(card).getByTestId('card-summary')).toHaveTextContent('1 on of 2: Alpha')
    expect(within(card).getByTestId('unsaved-chip')).toBeInTheDocument()
    expect(screen.getByTestId('agent-module-acme.a')).not.toBeVisible()
  })

  it('says on the closed card that nothing is on, that the list did not load, or that Auto has them all', () => {
    const line = () => screen.getByTestId('card-summary')
    const view = render(<AgentModulesSection opening={CLOSED} selectedIds={[]} onChange={vi.fn()} readOnly={false} />)
    expect(line()).toHaveTextContent(/^0 on of 1$/)
    state.isError = true
    view.rerender(<AgentModulesSection opening={CLOSED} selectedIds={[]} onChange={vi.fn()} readOnly={false} />)
    expect(line()).toHaveTextContent(MODULES_LOAD_ERROR)
    view.rerender(<AgentModulesSection opening={CLOSED} selectedIds={[]} onChange={vi.fn()} readOnly={false} isAuto />)
    expect(line()).toHaveTextContent(MODULES_AUTO_NOTE)
  })
})
