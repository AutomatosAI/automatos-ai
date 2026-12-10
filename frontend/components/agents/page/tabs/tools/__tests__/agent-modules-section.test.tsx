/**
 * PRD-297 §5.1 (US-101) — AgentModulesSection lists active modules, lets managers toggle up to 10,
 * hides off modules unless already selected (where they can only be removed), and stays read-only for viewers.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({
  rows: [] as Array<{ id: string; name: string; description: string; state: string }>,
  isLoading: false,
  isError: false,
}))

vi.mock('@/hooks/use-modules', () => ({
  useModules: () => ({ data: state.rows, isLoading: state.isLoading, isError: state.isError }),
}))

import { AgentModulesSection } from '../agent-modules-section'
import { MODULES_AUTO_NOTE, MODULES_EMPTY, MODULES_LIMIT, MODULES_LIMIT_NOTE, MODULES_OFF_BADGE } from '../tools-copy'

beforeEach(() => {
  state.rows = [
    { id: 'automatos.war-room', name: 'War Room', description: 'Incident diagnosis room', state: 'on' },
    { id: 'automatos.signals', name: 'Signals', description: 'Signal intake', state: 'off' },
    { id: 'automatos.executor', name: 'Executor', description: 'GitOps executor', state: 'not_allowed' },
  ]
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
    render(<AgentModulesSection selectedIds={[]} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-module-automatos.war-room')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-module-automatos.signals')).toBeNull()
    expect(screen.queryByTestId('agent-module-automatos.executor')).toBeNull()

    fireEvent.click(screen.getByRole('checkbox', { name: 'War Room' }))
    expect(onChange).toHaveBeenCalledWith(['automatos.war-room'])
  })

  it('lets a manager remove a previously saved module that is now switched off', () => {
    const onChange = vi.fn()
    render(<AgentModulesSection selectedIds={['automatos.signals']} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-module-automatos.signals')).toBeInTheDocument()
    expect(screen.getByText(MODULES_OFF_BADGE)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('checkbox', { name: 'Signals' }))
    expect(onChange).toHaveBeenCalledWith([])
  })

  it('stays read-only for a viewer without agents:update', () => {
    const onChange = vi.fn()
    render(<AgentModulesSection selectedIds={['automatos.war-room']} onChange={onChange} readOnly />)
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
    render(<AgentModulesSection selectedIds={ids} onChange={onChange} readOnly={false} />)
    expect(screen.getByTestId('agent-modules-limit-note')).toHaveTextContent(MODULES_LIMIT_NOTE)
    expect(screen.getByRole('checkbox', { name: 'Extra' })).toBeDisabled()
  })

  it('shows the empty message when no modules are on and shows the Auto note for Auto', () => {
    state.rows = []
    render(<AgentModulesSection selectedIds={[]} onChange={vi.fn()} readOnly={false} isAuto />)
    expect(screen.getByTestId('agent-modules-empty')).toHaveTextContent(MODULES_EMPTY)
    expect(screen.getByTestId('agent-modules-auto-note')).toHaveTextContent(MODULES_AUTO_NOTE)
  })
})
