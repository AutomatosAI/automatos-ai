/** Typing in a paragraph or a table cell keeps the layout's bold text and fallbacks. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import { BlockEditor } from '../BlockEditor'
import type { Block, Inline } from '../types'

const TOTAL: Inline[] = [
  { type: 'text', text: 'Total: ', marks: ['bold'] },
  { type: 'variable', path: 'data.total', fallback: '0' },
]
const EDITED = [...TOTAL, { type: 'text', text: ' EUR' }]

function editTotal(block: Block) {
  const onChange = vi.fn()
  render(<BlockEditor blocks={[block]} variables={[]} onChange={onChange} />)
  fireEvent.change(screen.getByDisplayValue('Total: {{data.total}}'), { target: { value: 'Total: {{data.total}} EUR' } })
  return onChange.mock.calls[0][0][0]
}

afterEach(cleanup)

describe('editing a block', () => {
  it('keeps the formatting of a paragraph', () => {
    expect(editTotal({ type: 'text', id: 'p', content: TOTAL }).content).toEqual(EDITED)
  })

  it('keeps the formatting of a table cell', () => {
    expect(editTotal({ type: 'table', id: 't', header: false, rows: [[TOTAL]] }).rows).toEqual([[EDITED]])
  })

  it('goes by the cursor when one of two equal variables is deleted', () => {
    const onChange = vi.fn()
    const net: Inline = { type: 'variable', path: 'data.total', fallback: 'net' }
    const gross: Inline = { type: 'variable', path: 'data.total', fallback: 'gross' }
    render(<BlockEditor blocks={[{ type: 'text', id: 'p', content: [net, gross] }]} variables={[]} onChange={onChange} />)
    const box = screen.getByDisplayValue('{{data.total}}{{data.total}}')
    fireEvent.change(box, { target: { value: '{{data.total}}', selectionStart: 0 } })
    expect(onChange.mock.calls[0][0][0].content).toEqual([gross])
  })
})
