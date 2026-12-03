/**
 * PRD-290 §4.3 — the closed Category picker shows the agent's category: one of `AGENT_CATEGORIES` with its
 * word, a stored category the list does not have (a Marketplace one) by its own name, and the placeholder
 * only when there is none. Showing it changes nothing.
 */
import type { ReactNode } from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

// Radix's select needs layout jsdom lacks: the trigger stands in as a plain box, the value as its placeholder.
vi.mock('@/components/ui/select', () => ({
  Select: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  SelectTrigger: ({ children, ...rest }: { children: ReactNode }) => <div {...rest}>{children}</div>,
  SelectValue: ({ placeholder }: { placeholder?: string }) => <span>{placeholder}</span>,
  SelectContent: () => null,
  SelectItem: () => null,
}))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))

import { CategoryPicker } from '../category-picker'
import { CATEGORY_PLACEHOLDER } from '../general-copy'

const onChange = vi.fn()

function trigger(value: string): HTMLElement {
  render(<CategoryPicker value={value} labelId="category-label" onChange={onChange} />)
  return screen.getByTestId('category-picker')
}

afterEach(() => {
  cleanup()
  onChange.mockReset()
})

describe('CategoryPicker, closed', () => {
  it('shows a stored category the list does not have by its name, not the placeholder, and changes nothing', () => {
    const shown = trigger('finance_ops')
    expect(shown).toHaveTextContent('finance_ops')
    expect(shown).not.toHaveTextContent(CATEGORY_PLACEHOLDER)
    expect(onChange).not.toHaveBeenCalled()
  })

  it('shows a listed category by its word', () => {
    expect(trigger('research')).toHaveTextContent('Research')
  })

  it('shows the placeholder only when there is no category', () => {
    expect(trigger('')).toHaveTextContent(CATEGORY_PLACEHOLDER)
  })
})
