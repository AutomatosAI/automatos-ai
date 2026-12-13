import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { DecisionInterviewCard, extractDecisionInterview } from '../decision-interview-card'

describe('EXP-012 DecisionInterviewCard & #1045 neutrality guard', () => {
  const details = {
    interview: {
      mode: 'interview',
      questions: [
        {
          id: 'scope',
          prompt: 'Which rollout scope?',
          options: [
            { label: 'Workspace-scoped', recommended: true, rationale: 'Matches IDEA-037.' },
            { label: 'Install-wide' },
          ],
        },
      ],
    },
  }

  it('extracts interview spec for normal planning questions and blocks it when answeredByApprovers=true (#1045)', () => {
    expect(extractDecisionInterview(details, false)).not.toBeNull()
    expect(extractDecisionInterview(details, true)).toBeNull()
  })

  it('renders Recommended badge, accepts Other free text, and locks formatted decisions', async () => {
    const spec = extractDecisionInterview(details, false)!
    const onSubmit = vi.fn()
    render(<DecisionInterviewCard spec={spec} busy={false} onSubmit={onSubmit} />)

    expect(screen.getByText('Recommended')).toBeTruthy()
    const lockBtn = screen.getByRole('button', { name: 'Lock decisions' }) as HTMLButtonElement
    expect(lockBtn.disabled).toBe(true)

    fireEvent.click(screen.getByText('Workspace-scoped'))
    fireEvent.change(screen.getByLabelText('Other for scope'), { target: { value: 'Pilot payments first' } })
    expect(lockBtn.disabled).toBe(false)

    fireEvent.click(lockBtn)
    expect(onSubmit).toHaveBeenCalledWith(
      '- **scope** (Which rollout scope?): Workspace-scoped; Other: Pilot payments first',
    )
  })
})
