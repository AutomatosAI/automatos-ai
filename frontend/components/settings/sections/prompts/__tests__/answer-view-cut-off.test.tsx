import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { PromptTestAnswer } from '@/lib/api/system-prompts'

import { AnswerView } from '../answer-view'
import { ANSWER_CUT_OFF } from '../copy'

afterEach(cleanup)

describe('AnswerView cut-off notice (PRD-317 US-101)', () => {
  it('shows the cut-off notice above checks while still rendering the answer text', () => {
    const answer: PromptTestAnswer = {
      answer: 'Partial answer text before limit',
      tool_calls: [],
      passed: true,
      error: null,
      cut: true,
      checks: [{ check: 'must_not_contain', text: 'forbidden', passed: true, why: null }],
    }

    render(
      <AnswerView
        heading="Version 6 · draft"
        answer={answer}
        parts={[{ kind: 'same', text: answer.answer }]}
        testId="draft-answer"
      />,
    )

    expect(screen.getByText('Partial answer text before limit')).toBeInTheDocument()
    const notice = screen.getByTestId('answer-cut-off')
    expect(notice).toHaveTextContent(ANSWER_CUT_OFF)
    const check = screen.getByTestId('answer-check')
    expect(notice.compareDocumentPosition(check) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('does not render the cut-off notice when answer.cut is absent', () => {
    const answer: PromptTestAnswer = {
      answer: 'Complete answer',
      tool_calls: [],
      passed: true,
      error: null,
      checks: [],
    }

    render(
      <AnswerView
        heading="Version 6 · draft"
        answer={answer}
        parts={[{ kind: 'same', text: answer.answer }]}
        testId="draft-answer"
      />,
    )

    expect(screen.queryByTestId('answer-cut-off')).not.toBeInTheDocument()
  })
})
