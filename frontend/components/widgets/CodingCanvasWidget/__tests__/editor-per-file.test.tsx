/**
 * Two open files never share an editor. Monaco takes a new value as an edit it can undo, so with one
 * editor for both, Undo after switching tabs brought the other file's text into this one.
 */
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

// An editor that treats a changed `value` as Monaco's wrapper does: applied silently, but undoable.
vi.mock('next/dynamic', async () => {
  const { useEffect, useRef } = await import('react')
  function Editor({ value, onChange }: { value: string; onChange: (value: string) => void }) {
    const history = useRef([value])
    useEffect(() => {
      if (history.current[history.current.length - 1] !== value) history.current = [...history.current, value]
    }, [value])
    const undo = () => {
      if (history.current.length < 2) return
      history.current = history.current.slice(0, -1)
      onChange(history.current[history.current.length - 1])
    }
    return (
      <div>
        <pre data-testid="text">{value}</pre>
        <button type="button" onClick={undo}>Undo</button>
      </div>
    )
  }
  return { default: () => Editor }
})

import type { OpenFileTab } from '../../types'
import { CodeEditor } from '../CodeEditor'

const file = (path: string, content: string): OpenFileTab => ({ path, name: path, language: 'plaintext', content })

describe('CodeEditor', () => {
  it('has nothing to undo after a switch to another open file', () => {
    const onContentChange = vi.fn()
    const { rerender } = render(<CodeEditor file={file('b.txt', 'text of b')} onContentChange={onContentChange} />)
    rerender(<CodeEditor file={file('a.txt', 'text of a')} onContentChange={onContentChange} />)

    expect(screen.getByTestId('text')).toHaveTextContent('text of a')
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(onContentChange).not.toHaveBeenCalled()
  })

  it('still undoes a change to the same file', () => {
    const onContentChange = vi.fn()
    const { rerender } = render(<CodeEditor file={file('a.txt', 'before')} onContentChange={onContentChange} />)
    rerender(<CodeEditor file={file('a.txt', 'after')} onContentChange={onContentChange} />)

    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(onContentChange).toHaveBeenCalledWith('a.txt', 'before')
  })
})
