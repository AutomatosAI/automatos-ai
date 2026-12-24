/**
 * PRD-319 US-107: when a save gives a Playbook a new webhook address, the editor stays open to show it and its button
 * becomes Done. A Playbook that already had its address closes as before.
 */
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const form = vi.hoisted(() => ({ updatePlaybook: vi.fn(), submitPlaybook: vi.fn(), address: null as string | null }))
vi.mock('@/hooks/use-playbook-form', () => ({
  usePlaybookForm: () => ({
    isSubmitting: false, lastSavedWebhookId: form.address,
    updatePlaybook: form.updatePlaybook, submitPlaybook: form.submitPlaybook,
  }),
}))
vi.mock('../playbook-input-builder', () => ({ PlaybookInputBuilder: () => null }))
vi.mock('../playbook-step-builder', () => ({ PlaybookStepBuilder: () => null }))
vi.mock('../playbook-execution-config', () => ({ PlaybookExecutionConfig: () => null }))
vi.mock('../playbook-schedule-config', () => ({ PlaybookScheduleConfig: () => null }))
vi.mock('../playbook-preview-panel', () => ({ PlaybookPreviewPanel: () => null }))
vi.mock('../playbook-step-versions', () => ({ useStepVersions: () => ({ source: undefined, changed: false }) }))

import { CreatePlaybookModal, type PlaybookFormValues } from '../create-playbook-modal'

const stored = (webhookId?: string): PlaybookFormValues => ({
  name: 'From Jira', description: '', inputs: '{}', outputs: '{}',
  steps: [{ step_id: 's1', order: 1, agent_id: '3', prompt_template: 'Read it', error_handling: 'stop' }],
  execution_config: {
    mode: 'sequential', max_retries: 3, timeout_per_step: 120000, total_timeout: 600000, auto_learning: true,
    parallel_limit: 5, memory_isolation: 'shared',
  },
  schedule_config: { type: 'trigger', cron_expression: '', trigger_config: {}, webhook_id: webhookId },
})

async function saveFromTheLastStep(initialData: PlaybookFormValues) {
  const onClose = vi.fn()
  const onSave = vi.fn()
  render(<CreatePlaybookModal open onClose={onClose} onSave={onSave} initialData={initialData} recipeId="from-jira-1" />)
  for (let i = 0; i < 3; i++) fireEvent.click(screen.getByText('Next'))
  await act(async () => { fireEvent.click(screen.getByText('Update Playbook')) })
  return { onClose, onSave }
}

beforeEach(() => {
  form.address = null
  form.updatePlaybook.mockReset().mockImplementation(async (_id: string, _data: unknown, done: (w?: string) => void) => {
    form.address = 'hook-new'
    done('hook-new')
  })
})
afterEach(cleanup)

describe('the editor after a save', () => {
  it('stays open for a new address, and Done closes it without saving again', async () => {
    const { onClose, onSave } = await saveFromTheLastStep(stored())

    expect(onClose).not.toHaveBeenCalled()
    expect(onSave).toHaveBeenCalledWith(expect.anything(), true)
    await act(async () => { fireEvent.click(screen.getByText('Done')) })
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(form.updatePlaybook).toHaveBeenCalledTimes(1)
  })

  it('closes when the Playbook already had its address', async () => {
    const { onClose, onSave } = await saveFromTheLastStep(stored('hook-old'))

    expect(onSave).toHaveBeenCalledWith(expect.anything(), false)
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})
