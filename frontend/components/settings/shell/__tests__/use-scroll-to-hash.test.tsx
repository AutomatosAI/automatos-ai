/**
 * PRD-293 §4.3 — a hash in a Settings address (`#model-limit`, `#model-provider-<name>`) is scrolled to once the
 * section has mounted: at once when its target is drawn, or when the target appears after the section's reads
 * land; once only, and never without a hash.
 */
import { useState } from 'react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useScrollToHash } from '../use-scroll-to-hash'

const scrollIntoView = vi.fn()
const original = Element.prototype.scrollIntoView

let showTarget: (shown: boolean) => void = () => {}

function Section({ initiallyShown }: { readonly initiallyShown: boolean }) {
  useScrollToHash()
  const [shown, setShown] = useState(initiallyShown)
  showTarget = setShown
  return (
    <div>
      <p>Header</p>
      {shown && <div id="model-provider-openai" data-testid="target" />}
    </div>
  )
}

beforeEach(() => {
  scrollIntoView.mockReset()
  Element.prototype.scrollIntoView = scrollIntoView
})

afterEach(() => {
  cleanup()
  Element.prototype.scrollIntoView = original
  window.history.replaceState(null, '', '/')
})

describe('useScrollToHash', () => {
  it('scrolls at once to a target that is already drawn', () => {
    window.history.replaceState(null, '', '/settings/models#model-provider-openai')
    const view = render(<Section initiallyShown />)

    expect(scrollIntoView).toHaveBeenCalledTimes(1)
    expect(scrollIntoView.mock.contexts[0]).toBe(view.getByTestId('target'))
  })

  it('waits for a target drawn later, then scrolls to it once', async () => {
    window.history.replaceState(null, '', '/settings/models#model-provider-openai')
    const view = render(<Section initiallyShown={false} />)
    expect(scrollIntoView).not.toHaveBeenCalled()

    act(() => showTarget(true))
    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1))
    expect(scrollIntoView.mock.contexts[0]).toBe(view.getByTestId('target'))

    act(() => showTarget(false))
    act(() => showTarget(true))
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(scrollIntoView).toHaveBeenCalledTimes(1)
  })

  it('does nothing without a hash', () => {
    render(<Section initiallyShown />)
    expect(scrollIntoView).not.toHaveBeenCalled()
  })
})
