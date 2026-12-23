/**
 * PRD-315 1.1, 1.10, 1.11 — the fold's memory and its links: what a person opened is still open the next time the
 * section is drawn, under the section's own name; a browser that refuses storage still folds; a link to something
 * inside a closed card, or to a closed card, opens it and then scrolls to it.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useScrollToHash } from '@/components/settings/shell/use-scroll-to-hash'
import { OpenCloseAll, SettingsCard } from '../settings-card'
import { openCardsKey, useCardState } from '../use-card-state'

const IDS = ['providers', 'openai'] as const

function Section({ keptAs }: { readonly keptAs?: string }) {
  useScrollToHash()
  const cards = useCardState(IDS, 'closed', keptAs)
  return (
    <div>
      <OpenCloseAll cards={cards} />
      <SettingsCard id="providers" title="Providers" summary="4 in use" {...cards.bind('providers')}>
        <SettingsCard id="model-provider-openai" title="OpenAI" summary="Key works" {...cards.bind('openai')}>
          <span id="setting-openai-key">API key row</span>
        </SettingsCard>
      </SettingsCard>
    </div>
  )
}

const header = (title: string) => screen.getByText(title).closest('button') as HTMLButtonElement
const isOpen = (title: string) => header(title).getAttribute('aria-expanded') === 'true'

const scrollIntoView = vi.fn()
const original = Element.prototype.scrollIntoView

beforeEach(() => {
  window.localStorage.clear()
  scrollIntoView.mockReset()
  Element.prototype.scrollIntoView = scrollIntoView
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Element.prototype.scrollIntoView = original
  window.history.replaceState(null, '', '/')
})

describe('what a person opened', () => {
  it('is still open when the section is drawn again', () => {
    const first = render(<Section keptAs="settings.test" />)
    fireEvent.click(header('Providers'))
    first.unmount()

    render(<Section keptAs="settings.test" />)
    expect(isOpen('Providers')).toBe(true)
    expect(isOpen('OpenAI')).toBe(false)
  })

  it('is kept for the section it was opened in, not for others', () => {
    const first = render(<Section keptAs="settings.test" />)
    fireEvent.click(header('Providers'))
    first.unmount()

    render(<Section keptAs="settings.other" />)
    expect(isOpen('Providers')).toBe(false)
  })

  it('is not kept for a section without a name', () => {
    const first = render(<Section />)
    fireEvent.click(header('Providers'))
    first.unmount()

    render(<Section />)
    expect(isOpen('Providers')).toBe(false)
  })

  it('starts as the section says when what was kept cannot be read', () => {
    window.localStorage.setItem(openCardsKey('settings.test'), '["not", "cards"]')
    render(<Section keptAs="settings.test" />)
    expect(isOpen('Providers')).toBe(false)
    fireEvent.click(header('Providers'))
    expect(isOpen('Providers')).toBe(true)
  })

  it('still opens and closes in a browser that refuses storage', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new DOMException('refused') })
    render(<Section keptAs="settings.refused" />)
    fireEvent.click(header('Providers'))
    expect(isOpen('Providers')).toBe(true)
    fireEvent.click(header('Providers'))
    expect(isOpen('Providers')).toBe(false)
  })
})

describe('a link into a closed card', () => {
  it('opens every card around the row it names, then scrolls to the row once', async () => {
    window.history.replaceState(null, '', '/settings/models#setting-openai-key')
    render(<Section />)

    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1))
    expect(isOpen('Providers')).toBe(true)
    expect(isOpen('OpenAI')).toBe(true)
    expect(scrollIntoView.mock.contexts[0]).toBe(screen.getByText('API key row'))
  })

  it('opens the card itself when it names a card', async () => {
    window.history.replaceState(null, '', '/settings/models#model-provider-openai')
    render(<Section />)

    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1))
    expect(isOpen('Providers')).toBe(true)
    expect(isOpen('OpenAI')).toBe(true)
  })

  it('leaves the other cards closed', async () => {
    window.history.replaceState(null, '', '/settings/models#providers')
    render(<Section />)

    await waitFor(() => expect(isOpen('Providers')).toBe(true))
    expect(isOpen('OpenAI')).toBe(false)
  })
})

describe('the header of a card that opens and closes', () => {
  it('keeps its summary out of the heading, and describes its button with it', () => {
    render(<Section />)
    expect(screen.getByRole('heading', { name: 'Providers' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Providers' })).toHaveAccessibleDescription('4 in use')
    expect(screen.getByText('4 in use').closest('h2')).toBeNull()
  })
})
