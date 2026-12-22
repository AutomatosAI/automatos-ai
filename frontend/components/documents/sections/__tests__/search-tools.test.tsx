/**
 * PRD-315 4.12 — the tools that had tabs of their own are folded under the search: closed, they draw and read nothing;
 * opened, they stay as they were left, and the page comes back the same way.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useEffect, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const read = vi.hoisted(() => vi.fn())
vi.mock('@/components/knowledge/MultimodalKnowledgePanel', () => ({
  MultimodalKnowledgePanel: () => {
    useEffect(() => { read() }, [])
    return <div data-testid="extracted-panel" />
  },
}))
vi.mock('@/components/context/rag-context-builder', () => ({
  RAGContextBuilder: () => {
    const [question, setQuestion] = useState('')
    return <input aria-label="Test question" value={question} onChange={(event) => setQuestion(event.target.value)} />
  },
}))

import { SearchTools } from '../search-tools'

const card = (name: string) => screen.getByRole('button', { name })
const EXTRACTED = 'Tables, images and formulas'

beforeEach(() => {
  localStorage.clear()
  read.mockReset()
})
afterEach(cleanup)

describe('the tools under the search', () => {
  it('are closed, with what each is for, and read nothing until opened', () => {
    render(<SearchTools />)
    expect([card(EXTRACTED), card('Advanced')].map((button) => button.getAttribute('aria-expanded'))).toEqual(['false', 'false'])
    expect(screen.getByText('Test what an agent is given for a question.')).toBeInTheDocument()
    expect(screen.queryByTestId('extracted-panel')).toBeNull()
    expect(screen.queryByLabelText('Test question')).toBeNull()
    fireEvent.click(card(EXTRACTED))
    expect(screen.getByTestId('extracted-panel')).toBeVisible()
    expect(read).toHaveBeenCalledTimes(1)
    expect(screen.queryByLabelText('Test question')).toBeNull()
  })

  it('Advanced holds the test tool, and keeps what was typed when it is closed and opened again', () => {
    render(<SearchTools />)
    fireEvent.click(card('Advanced'))
    fireEvent.change(screen.getByLabelText('Test question'), { target: { value: 'Which contracts end this year?' } })
    fireEvent.click(card('Advanced'))
    expect(screen.getByLabelText('Test question')).not.toBeVisible()
    fireEvent.click(card('Advanced'))
    expect(screen.getByLabelText('Test question')).toHaveValue('Which contracts end this year?')
  })

  it('comes back as it was left', () => {
    render(<SearchTools />)
    fireEvent.click(card('Advanced'))
    cleanup()
    render(<SearchTools />)
    expect(card('Advanced')).toHaveAttribute('aria-expanded', 'true')
    expect(card(EXTRACTED)).toHaveAttribute('aria-expanded', 'false')
  })
})
