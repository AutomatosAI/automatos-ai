/**
 * PRD-293 §4.3 — a hash in a Settings address (`#model-limit`, `#model-provider-<name>`) is scrolled to once the
 * section has mounted: at once when its target is drawn, or when the target appears after the section's reads
 * land; once only, and never without a hash.
 */
import { useState } from 'react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { OPEN_FOLD_EVENT } from '@/components/shared/fold/open-folds'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import { useFollowHashOnce, useScrollToHash } from '../use-scroll-to-hash'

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

  it('asks a closed card again when it was not listening yet (PRD-315 8.3)', async () => {
    window.history.replaceState(null, '', '/settings/appearance#look')
    render(<Section initiallyShown={false} />)
    const card = document.createElement('section')
    card.id = 'look'
    card.innerHTML = '<div data-fold-body hidden></div>'
    const body = card.firstElementChild as HTMLElement
    document.body.append(card)
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(scrollIntoView).not.toHaveBeenCalled()

    body.addEventListener(OPEN_FOLD_EVENT, () => { body.hidden = false })
    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1))
    expect(scrollIntoView.mock.contexts[0]).toBe(card)
    card.remove()
  })

  it('does nothing without a hash', () => {
    render(<Section initiallyShown />)
    expect(scrollIntoView).not.toHaveBeenCalled()
  })
})

/** A section whose part sits in the open until its read lands, and then belongs in a closed card. */
function Moves({ settled, moved }: { readonly settled: boolean; readonly moved: boolean }) {
  const [open, setOpen] = useState(false)
  useFollowHashOnce(settled)
  const part = <div id="model-provider-openai" data-testid="target" />
  return (
    <div>
      {!moved && part}
      <SettingsCard title="Add a provider" open={open} onOpenChange={setOpen}>{moved && part}</SettingsCard>
    </div>
  )
}

describe('useFollowHashOnce', () => {
  const AT_THE_PART = '/settings/models#model-provider-openai'
  const isOpen = (view: ReturnType<typeof render>) => view.getByRole('button', { name: 'Add a provider' }).getAttribute('aria-expanded')

  it('goes to a part that moved into a closed card once the reads landed, and only then', async () => {
    window.history.replaceState(null, '', AT_THE_PART)
    const view = render(<Moves settled={false} moved={false} />)
    expect(scrollIntoView).not.toHaveBeenCalled()

    view.rerender(<Moves settled moved />)
    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1))
    expect(isOpen(view)).toBe('true')
    expect(scrollIntoView.mock.contexts[0]).toBe(view.getByTestId('target'))
  })

  it('leaves the page where it is when the part did not move, or nothing is named', () => {
    window.history.replaceState(null, '', AT_THE_PART)
    render(<Moves settled moved={false} />)
    cleanup()
    window.history.replaceState(null, '', '/settings/models')
    const view = render(<Moves settled moved />)
    expect(scrollIntoView).not.toHaveBeenCalled()
    expect(isOpen(view)).toBe('false')
  })
})
