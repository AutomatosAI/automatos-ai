/** The approval queue and the upload page draw a scan's verdict and findings from the same parts. */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { LlmFindingRow, StaticFindingRow, VerdictBadge } from '../scan-parts'

const FINDING = {
  type: 'shell', category: 'execution', severity: 'high', file: 'run.sh', line: 12, description: 'Runs a command.',
  matched_text: 'rm -r', evidence: 'It deletes files.',
}

afterEach(cleanup)

describe('scan parts', () => {
  it.each([['safe', 'Safe'], ['review_required', 'Review Required'], ['blocked', 'Blocked'], [null, 'Pending']])('the verdict %s reads %s', (verdict, text) => {
    render(<VerdictBadge verdict={verdict} />)
    expect(screen.getByText(text)).toBeInTheDocument()
  })

  it('a static finding names its type, its line and what matched', () => {
    render(<StaticFindingRow finding={FINDING} />)
    for (const text of ['high', 'shell', 'Runs a command.', 'run.sh:12', 'Match: rm -r']) expect(screen.getByText(text)).toBeInTheDocument()
    expect(screen.queryByText(/Evidence/)).toBeNull()
  })

  it('an LLM finding names its category, its file and its evidence', () => {
    render(<LlmFindingRow finding={FINDING} />)
    for (const text of ['high', 'execution', 'run.sh', 'Evidence: It deletes files.']) expect(screen.getByText(text)).toBeInTheDocument()
    expect(screen.queryByText(/Match/)).toBeNull()
  })
})
