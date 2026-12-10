/**
 * PRD-298 US-201: the step builder's review gate. Offered on an agent step after the first; on,
 * it sends the work back to the nearest earlier step, 2 times, and both can be changed. A gate
 * step may not skip on error, from either side.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useForm, FormProvider } from 'react-hook-form'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PlaybookFormStep, PlaybookFormValues } from '../../create-playbook-modal'
import { ErrorHandlingField, ReviewGateControl } from '../review-gate-control'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

function step(order: number, extra: Partial<PlaybookFormStep> = {}): PlaybookFormStep {
  return {
    step_id: `s${order}`, order, agent_id: '7', prompt_template: `Do part ${order}.`, error_handling: 'stop', pre_exec: '',
    ...extra,
  }
}

function Builder({ steps, index }: { steps: PlaybookFormStep[]; index: number }) {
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
  const current = methods.watch('steps')
  return (
    <FormProvider {...methods}>
      <ErrorHandlingField index={index} />
      <ReviewGateControl index={index} agents={[{ id: 7, name: 'Writer' }]} />
      <output data-testid="steps">{JSON.stringify(current)}</output>
    </FormProvider>
  )
}

function stepsNow(): PlaybookFormStep[] {
  return JSON.parse(screen.getByTestId('steps').textContent || '[]')
}

const theSwitch = () => screen.getByRole('switch', { name: 'Review gate' })

afterEach(() => {
  cleanup()
})

describe('the review gate in the step builder', () => {
  it('is not offered on step 1', () => {
    render(<Builder steps={[step(1), step(2)]} index={0} />)
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.getByLabelText('Error Handling')).toBeInTheDocument()
    expect(screen.queryByText(/is off while this step has a review gate/)).toBeNull()
  })

  it('is not offered on a document step, and a document step is never a target', () => {
    const steps = [step(1), step(2, { type: 'generate_document', agent_id: '' }), step(3), step(4)]
    const { unmount } = render(<Builder steps={steps} index={1} />)
    expect(screen.queryByRole('switch')).toBeNull()
    unmount()
    render(<Builder steps={steps} index={3} />)
    fireEvent.click(theSwitch())
    expect(stepsNow()[3].review_gate).toEqual({ send_back_to: 3, max_loops: 2 })
    expect(screen.getAllByRole('option', { name: /^Step \d/ }).map((o) => o.textContent)).toEqual(['Step 1 (Writer)', 'Step 3 (Writer)'])
  })

  it('switched on, sends the work back to the nearest earlier step, 2 times', () => {
    render(<Builder steps={[step(1), step(2), step(3)]} index={2} />)
    fireEvent.click(theSwitch())
    expect(stepsNow()[2].review_gate).toEqual({ send_back_to: 2, max_loops: 2 })
    expect(screen.getByLabelText('Send the work back to')).toHaveValue('2')
    expect(screen.getByRole('option', { name: 'Step 1 (Writer)' })).toBeInTheDocument()
    expect(screen.queryByRole('option', { name: 'Step 3 (Writer)' })).toBeNull()
    expect(screen.getByText(/the work goes back to the chosen step with its findings/)).toBeInTheDocument()
  })

  it('takes the step and the number of times chosen', () => {
    render(<Builder steps={[step(1), step(2), step(3)]} index={2} />)
    fireEvent.click(theSwitch())
    fireEvent.change(screen.getByLabelText('Send the work back to'), { target: { value: '1' } })
    fireEvent.change(screen.getByLabelText('How many times'), { target: { value: '4' } })
    expect(stepsNow()[2].review_gate).toEqual({ send_back_to: 1, max_loops: 4 })
  })

  it('an existing gate loads switched on; switched off, the step has no review_gate key', () => {
    render(<Builder steps={[step(1), step(2, { review_gate: { send_back_to: 1, max_loops: 3 } })]} index={1} />)
    expect(theSwitch()).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByLabelText('How many times')).toHaveValue('3')
    fireEvent.click(theSwitch())
    expect(stepsNow()[1]).not.toHaveProperty('review_gate')
  })

  it('cannot be switched on while the step skips on error, and says why', () => {
    render(<Builder steps={[step(1), step(2, { error_handling: 'skip' })]} index={1} />)
    expect(theSwitch()).toBeDisabled()
    expect(screen.getByText(/Not available with "Skip Step" error handling/)).toBeInTheDocument()
    expect(theSwitch()).toHaveAccessibleDescription(/the work goes back to the chosen step.*Not available with "Skip Step"/)
  })

  it('while on, "Skip Step" cannot be chosen as the error handling', () => {
    render(<Builder steps={[step(1), step(2, { review_gate: { send_back_to: 1 } })]} index={1} />)
    expect(screen.getByRole('option', { name: 'Skip Step' })).toBeDisabled()
    expect(screen.getByRole('option', { name: 'Retry Step' })).not.toBeDisabled()
    expect(screen.getByLabelText('Error Handling')).toHaveAccessibleDescription(/"Skip Step" is off while this step has a review gate/)
    expect(theSwitch()).toHaveAccessibleDescription(/^If this step asks for changes/)
  })
})
