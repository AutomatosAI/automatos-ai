import React from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SAAS_LAUNCH_GRILL_QUESTIONS } from '@/lib/dashboards/chat-artifact-helpers'
import { GrillMeCard } from '../grill-me-card'

afterEach(() => cleanup())

describe('GrillMeCard (EXP-022 / IDEA-041)', () => {
  it('pre-selects recommended options, accepts Other free text, and submits structured answers', () => {
    const onSubmit = vi.fn()
    render(
      <GrillMeCard
        title="Q1 Launch"
        questions={SAAS_LAUNCH_GRILL_QUESTIONS}
        onSubmit={onSubmit}
      />,
    )

    expect(screen.getByText('Recommended')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /Next/i }))
    expect(screen.getByText('2 / 3')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /Other \(specify\)/i }))
    fireEvent.change(screen.getByPlaceholderText(/Type your preferred approach/i), {
      target: { value: 'Add mobile Go support in Wave 2' },
    })

    fireEvent.click(screen.getByRole('button', { name: /Next/i }))
    expect(screen.getByText('3 / 3')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /Lock decisions/i }))

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const answers = onSubmit.mock.calls[0][0]
    expect(answers).toHaveLength(3)
    expect(answers[1].otherText).toBe('Add mobile Go support in Wave 2')
  })
})
