/**
 * PRD-307 §4.3 — "Versions and tests" in the Playbook editor: each saved step with a prompt has it, under the
 * Playbook's number and the step's id; a document step, a step added now and a new Playbook have none. It starts with
 * the prompt typed and not saved yet. When a version goes live, the editor's step takes its words, so the editor's
 * Save cannot put the old ones back, and the library reads again as the editor closes, even by Cancel.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const form = vi.hoisted(() => ({ updatePlaybook: vi.fn(), submitPlaybook: vi.fn() }))
vi.mock('@/hooks/use-playbook-form', () => ({
  usePlaybookForm: () => ({ isSubmitting: false, lastSavedWebhookId: undefined, ...form }),
}))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [{ id: 3, name: 'Ada', status: 'active' }], isLoading: false }) }))
vi.mock('@/components/prompts/versions-and-tests', () => import('@/components/prompts/__tests__/trigger-double'))
vi.mock('../playbook-input-builder', () => ({ PlaybookInputBuilder: () => null }))
vi.mock('../playbook-execution-config', () => ({ PlaybookExecutionConfig: () => null }))
vi.mock('../playbook-schedule-config', () => ({ PlaybookScheduleConfig: () => null }))
vi.mock('../playbook-preview-panel', () => ({ PlaybookPreviewPanel: () => null }))
vi.mock('../review-gate/review-gate-control', () => ({
  ErrorHandlingField: () => null, ReviewGateControl: (): ReactNode => null, keepGatesValid: (_before: unknown, after: unknown) => after,
}))

import { WENT_LIVE, givenTo } from '@/components/prompts/__tests__/trigger-double'
import { STEP_NOTE } from '@/components/prompts/copy'
import { CreatePlaybookModal, type PlaybookFormStep, type PlaybookFormValues } from '../create-playbook-modal'

const GATHER: PlaybookFormStep = { step_id: 'gather', order: 1, agent_id: '3', prompt_template: 'Gather the numbers', error_handling: 'stop' }
const DOCUMENT: PlaybookFormStep = { step_id: 'write-up', order: 2, agent_id: '3', prompt_template: '', error_handling: 'stop', type: 'generate_document' }
const STORED: PlaybookFormValues = {
  name: 'Weekly digest', description: '', inputs: '{}', outputs: '{}', steps: [GATHER, DOCUMENT],
  execution_config: {
    mode: 'sequential', max_retries: 3, timeout_per_step: 120000, total_timeout: 600000, auto_learning: true,
    parallel_limit: 5, memory_isolation: 'shared',
  },
  schedule_config: { type: 'manual', cron_expression: '', trigger_config: {} },
}

function openSteps(playbookRowId: number | undefined = 7) {
  const onClose = vi.fn()
  const onStepsChanged = vi.fn()
  render(
    <CreatePlaybookModal
      open onClose={onClose} initialData={STORED} recipeId="weekly-digest-1" playbookRowId={playbookRowId}
      onStepsChanged={onStepsChanged}
    />,
  )
  fireEvent.click(screen.getByText('Next'))
  return { onClose, onStepsChanged }
}

const gather = () => screen.getByTestId('versions-7:gather')

beforeEach(() => {
  form.updatePlaybook.mockReset()
  form.submitPlaybook.mockReset()
})
afterEach(cleanup)

describe('Versions and tests in the Playbook editor', () => {
  it('is under each saved step that has a prompt, and no other', () => {
    openSteps()
    expect(givenTo(gather())).toEqual({
      kind: 'playbook_step', target: '7:gather', unsavedWords: null, dialogNote: STEP_NOTE,
    })
    fireEvent.click(screen.getByText('Add Step'))
    expect(screen.getAllByTestId(/^versions-/)).toHaveLength(1)
  })

  it('is not there for a Playbook whose steps are not kept under the workspace', () => {
    render(<CreatePlaybookModal open onClose={vi.fn()} initialData={STORED} recipeId="weekly-digest-1" />)
    fireEvent.click(screen.getByText('Next'))
    expect(screen.getByDisplayValue('Gather the numbers')).toBeInTheDocument()
    expect(screen.queryByTestId(/^versions-/)).toBeNull()
  })

  it('is not there for two steps with one id, which it could not tell apart', () => {
    const steps = [GATHER, { ...GATHER, order: 2, prompt_template: 'Check the numbers' }]
    render(<CreatePlaybookModal open onClose={vi.fn()} initialData={{ ...STORED, steps }} recipeId="weekly-digest-1" playbookRowId={7} />)
    fireEvent.click(screen.getByText('Next'))
    expect(screen.getByDisplayValue('Check the numbers')).toBeInTheDocument()
    expect(screen.queryByTestId(/^versions-/)).toBeNull()
  })

  it('starts with the prompt typed and not saved yet', () => {
    openSteps()
    fireEvent.change(screen.getByDisplayValue('Gather the numbers'), { target: { value: 'Gather last week’s numbers' } })
    expect(givenTo(gather())).toMatchObject({ unsavedWords: 'Gather last week’s numbers' })
  })

  it('puts the words that went live in the step, and tells the library on Cancel', () => {
    const { onClose, onStepsChanged } = openSteps()
    fireEvent.change(screen.getByDisplayValue('Gather the numbers'), { target: { value: 'Half a thought' } })
    fireEvent.click(screen.getByText('went live'))
    expect(screen.getByDisplayValue(WENT_LIVE)).toBeInTheDocument()
    expect(givenTo(gather())).toMatchObject({ unsavedWords: null })
    expect(onStepsChanged).not.toHaveBeenCalled()

    fireEvent.click(screen.getByText('Cancel'))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onStepsChanged).toHaveBeenCalledTimes(1)
  })

  it('tells the library nothing when no version went live', () => {
    const { onClose, onStepsChanged } = openSteps()
    fireEvent.click(screen.getByText('Cancel'))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onStepsChanged).not.toHaveBeenCalled()
  })
})
