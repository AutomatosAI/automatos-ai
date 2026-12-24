/**
 * The Playbook dialogs' state, shared by the Classic and the Studio library.
 *
 * `editDataOf` is the editor's starting values for a stored Playbook (moved out
 * of the Classic library's edit handler); `usePlaybookDialogState` holds which
 * dialog is open and builds those values once, when the editor opens: the
 * editor resets its form whenever they change identity while it is open.
 */
import { describe, it, expect } from 'vitest'
import { act, renderHook } from '@testing-library/react'

import {
  editDataOf,
  ownPlaybookRowId,
  playbookAddress,
  viewQueryAddress,
  usePlaybookDialogState,
  type DialogPlaybook,
} from '../playbook-dialog-state'

const STORED: DialogPlaybook = {
  id: 7,
  template_id: 'weekly-digest-1',
  name: 'Weekly digest',
  description: 'Summarise the week.',
  inputs: { topic: 'sales' },
  outputs: '{"summary": "text"}',
  steps: [
    { step_id: 'gather', order: 1, agent_id: 3, prompt_template: 'Gather the numbers', error_handling: 'retry' },
    {
      step_id: 'check',
      order: 2,
      agent_id: 4,
      prompt_template: 'Check the draft',
      review_gate: { send_back_to: 1, max_loops: 3 },
    },
  ],
  execution_config: {
    mode: 'parallel',
    max_retries: 1,
    per_step_timeout: 30,
    total_timeout: 300,
    auto_learn: false,
    parallel_limit: 2,
    memory_isolation: 'isolated',
  },
  schedule_config: {
    type: 'cron',
    cron_expression: '0 9 * * 1',
    trigger_config: { event: 'deploy' },
    webhook_id: 'hook-1',
  },
}

describe('editDataOf', () => {
  it("brings a stored Playbook's steps, review gate, timeouts and schedule into the editor", () => {
    const data = editDataOf(STORED)

    expect(data.name).toBe('Weekly digest')
    expect(data.description).toBe('Summarise the week.')
    expect(data.inputs).toBe(JSON.stringify({ topic: 'sales' }, null, 2))
    expect(data.outputs).toBe('{"summary": "text"}')
    expect(data.steps).toEqual([
      {
        step_id: 'gather', order: 1, agent_id: '3', prompt_template: 'Gather the numbers',
        pass_to: undefined, error_handling: 'retry', pre_exec: '',
      },
      {
        step_id: 'check', order: 2, agent_id: '4', prompt_template: 'Check the draft',
        pass_to: undefined, error_handling: 'stop', pre_exec: '',
        review_gate: { send_back_to: 1, max_loops: 3 },
      },
    ])
    expect(data.execution_config).toEqual({
      mode: 'parallel',
      max_retries: 1,
      timeout_per_step: 30_000, // stored in seconds, edited in milliseconds
      total_timeout: 300_000,
      auto_learning: false,
      parallel_limit: 2,
      memory_isolation: 'isolated',
    })
    expect(data.schedule_config).toEqual({
      type: 'cron',
      cron_expression: '0 9 * * 1',
      trigger_config: { event: 'deploy' },
      webhook_id: 'hook-1',
    })
  })

  it("gives the editor's defaults when the stored config is empty", () => {
    const data = editDataOf({ id: 8, name: 'Bare', execution_config: {}, schedule_config: null })

    expect(data).toEqual({
      name: 'Bare',
      description: '',
      inputs: '{}',
      outputs: '{}',
      steps: [],
      execution_config: {
        mode: 'sequential',
        max_retries: 3,
        timeout_per_step: 120_000,
        total_timeout: 600_000,
        auto_learning: true,
        parallel_limit: 5,
        memory_isolation: 'shared',
      },
      schedule_config: { type: 'manual', cron_expression: '', trigger_config: {}, webhook_id: undefined },
    })
  })

  it("keeps the timer's zone, which the editor says its times with", () => {
    const schedule_config = { type: 'cron', cron_expression: '0 9 * * *', timezone: 'Asia/Tokyo' }
    expect(editDataOf({ ...STORED, schedule_config }).schedule_config.timezone).toBe('Asia/Tokyo')
  })

  it('leaves the stored Playbook as it was', () => {
    const before = JSON.stringify(STORED)
    editDataOf(STORED)
    expect(JSON.stringify(STORED)).toBe(before)
  })
})

describe("a Playbook's address", () => {
  it('is its template id, else its number', () => {
    expect(playbookAddress({ template_id: 'weekly-digest-1', id: 7 })).toBe('weekly-digest-1')
    expect(playbookAddress({ id: 7 })).toBe('7')
  })

  it("for the details dialog's queries, is its template id, else its recipe id", () => {
    expect(viewQueryAddress({ template_id: 'weekly-digest-1', recipe_id: 'r-1' })).toBe('weekly-digest-1')
    expect(viewQueryAddress({ recipe_id: 'r-1' })).toBe('r-1')
    expect(viewQueryAddress({})).toBeUndefined()
  })
})

describe('usePlaybookDialogState', () => {
  it('starts closed and opens each dialog for its Playbook', () => {
    const { result } = renderHook(() => usePlaybookDialogState())
    expect(result.current.state).toEqual({ kind: 'closed' })

    act(() => result.current.view(STORED))
    expect(result.current.state).toEqual({ kind: 'view', playbook: STORED })

    act(() => result.current.remove(STORED))
    expect(result.current.state).toEqual({ kind: 'delete', playbook: STORED })

    act(() => result.current.create())
    expect(result.current.state).toEqual({ kind: 'create' })

    act(() => result.current.close())
    expect(result.current.state).toEqual({ kind: 'closed' })
  })

  it("edit opens the editor with the Playbook's address and starting values", () => {
    const { result } = renderHook(() => usePlaybookDialogState())

    act(() => result.current.edit(STORED))

    expect(result.current.state).toEqual({
      kind: 'edit',
      playbookId: 'weekly-digest-1',
      playbookRowId: 7,
      initialData: editDataOf(STORED),
    })
  })

  it("gives a number to keep step versions under only for a Playbook of the workspace's own (PRD-307)", () => {
    expect(ownPlaybookRowId(STORED)).toBe(7)
    expect(ownPlaybookRowId({ id: '7' })).toBe(7)
    expect(ownPlaybookRowId({ ...STORED, is_system: true })).toBeUndefined()
    expect(ownPlaybookRowId({ ...STORED, is_marketplace_item: true })).toBeUndefined()
    expect(ownPlaybookRowId({ id: null })).toBeUndefined()
  })

  it('keeps the same starting values object across re-renders after one edit()', () => {
    const { result, rerender } = renderHook(() => usePlaybookDialogState())
    act(() => result.current.edit(STORED))
    const state = result.current.state
    if (state.kind !== 'edit') throw new Error('the editor did not open')
    const first = state.initialData

    rerender()
    rerender()

    const after = result.current.state
    if (after.kind !== 'edit') throw new Error('the editor closed')
    expect(after.initialData).toBe(first)
  })
})
