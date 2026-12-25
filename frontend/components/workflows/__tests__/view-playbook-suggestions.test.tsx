/** Apply is offered only for a suggestion it does something with: a new prompt, which opens the editor. */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ViewPlaybookModal } from '../view-playbook-modal'

const DIGEST = { id: 7, name: 'Weekly digest', owner_type: 'workspace', steps: [{ order: 1, prompt_template: 'Summarise.', agent_id: 3 }] }

const suggestion = (type: string, description: string) => ({ type, description, priority: 'medium' })
const answered = (suggestions: unknown[]) => ({
  recipe_id: 'weekly-digest-1', quality_score: null, suggestions, patterns: [], performance_metrics: null,
  last_analyzed_at: null, analysis_count: 1,
})

function openSuggestions(suggestions: unknown[]) {
  const onEdit = vi.fn()
  render(<ViewPlaybookModal open onClose={() => {}} recipe={DIGEST} suggestions={answered(suggestions)} onEdit={onEdit} />)
  fireEvent.click(screen.getByRole('button', { name: /^Suggestions/ }))
  return onEdit
}

afterEach(cleanup)

describe("the suggestions in a Playbook's details", () => {
  it('show another model and another tool without a button that does nothing', () => {
    openSuggestions([suggestion('model_upgrade', 'Use a stronger model.'), suggestion('tool_addition', 'Add a search tool.')])
    expect(screen.getByText('Use a stronger model.')).toBeInTheDocument()
    expect(screen.getByText('Add a search tool.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Apply' })).toBeNull()
  })

  it('open the editor from a new prompt', () => {
    const onEdit = openSuggestions([suggestion('prompt_rewrite', 'Name the readers.')])
    fireEvent.click(screen.getByRole('button', { name: 'Apply' }))
    expect(onEdit).toHaveBeenCalledTimes(1)
  })
})
