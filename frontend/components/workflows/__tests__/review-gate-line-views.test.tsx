/**
 * PRD-298 US-202: where a Playbook's steps are listed read-only, a step with a review gate says
 * where it sends the work back and how many times; a step with no gate shows no such line.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { useForm, FormProvider } from 'react-hook-form'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PlaybookFormStep, PlaybookFormValues } from '../create-playbook-modal'
import { PlaybookPreviewPanel } from '../playbook-preview-panel'
import { PlaybookStepSummary } from '../playbook-step-summary'

vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [], isLoading: false }) }))

function step(order: number, extra: Partial<PlaybookFormStep> = {}): PlaybookFormStep {
  return {
    step_id: `s${order}`, order, agent_id: '7', prompt_template: `Do part ${order}.`, error_handling: 'stop', pre_exec: '',
    ...extra,
  }
}

function Preview({ steps }: { steps: PlaybookFormStep[] }) {
  const methods = useForm<PlaybookFormValues>({
    defaultValues: {
      name: 'Build then review', description: '', inputs: '{}', outputs: '{}', steps,
      execution_config: {
        mode: 'sequential', max_retries: 1, timeout_per_step: 120000, total_timeout: 600000, auto_learning: true,
        parallel_limit: 5, memory_isolation: 'shared',
      },
      schedule_config: { type: 'manual', cron_expression: '', trigger_config: {} },
    },
  })
  return (
    <FormProvider {...methods}>
      <PlaybookPreviewPanel />
    </FormProvider>
  )
}

afterEach(() => {
  cleanup()
})

describe('the Playbook view', () => {
  it('shows a configured gate on its step', () => {
    render(<PlaybookStepSummary step={{ order: 3, prompt_template: 'Review it.', review_gate: { send_back_to: 1, max_loops: 3 } }} />)
    expect(screen.getByText('Sends back to step 1, up to 3 times.')).toBeInTheDocument()
  })
  it('shows the default number of times when the gate leaves it out', () => {
    render(<PlaybookStepSummary step={{ order: 2, prompt_template: 'Review it.', review_gate: { send_back_to: 1 } }} />)
    expect(screen.getByText('Sends back to step 1, up to 2 times.')).toBeInTheDocument()
  })
  it('shows no gate line for a step with no gate', () => {
    render(<PlaybookStepSummary step={{ order: 1, prompt_template: 'Write it.', error_handling: 'stop' }} />)
    expect(screen.getByText('Write it.')).toBeInTheDocument()
    expect(screen.queryByText(/Sends back to step/)).toBeNull()
  })
})

describe("the form's preview", () => {
  it('shows each gate on its step, with the default when the number is left out', () => {
    render(<Preview steps={[
      step(1), step(2, { review_gate: { send_back_to: 1, max_loops: 4 } }), step(3, { review_gate: { send_back_to: 2 } }),
    ]} />)
    expect(screen.getByText('Sends back to step 1, up to 4 times.')).toBeInTheDocument()
    expect(screen.getByText('Sends back to step 2, up to 2 times.')).toBeInTheDocument()
  })
  it('shows no gate line when no step has a gate', () => {
    render(<Preview steps={[step(1), step(2)]} />)
    expect(screen.getByText('Order of the steps')).toBeInTheDocument()
    expect(screen.queryByText(/Sends back to step/)).toBeNull()
  })
})
