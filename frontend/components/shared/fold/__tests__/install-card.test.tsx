/**
 * PRD-293 §4.9 — the operator's card on the same page as the workspace's setting: the chip "For the whole
 * install" in words, its title and line, its rows; it opens and closes like any card. A workspace's card has no
 * such chip.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { InstallCard, SettingsCard } from '../settings-card'

afterEach(() => {
  cleanup()
})

describe('the "For the whole install" card', () => {
  it('carries the chip in words above its title, with its line and rows', () => {
    render(
      <InstallCard alwaysOpen title="Auto Live for the install" description="Only you see this card.">
        <span>Auto Live for this install</span>
      </InstallCard>,
    )
    expect(screen.getByTestId('install-chip')).toHaveTextContent('For the whole install')
    expect(screen.getByTestId('install-chip')).toHaveAttribute('data-tone', 'info')
    expect(screen.getByRole('heading', { name: 'Auto Live for the install' })).toBeInTheDocument()
    expect(screen.getByText('Only you see this card.')).toBeInTheDocument()
    expect(screen.getByText('Auto Live for this install')).toBeVisible()
  })

  it('opens and closes like any card when the section gives it the state', () => {
    const onOpenChange = vi.fn()
    render(
      <InstallCard title="Models for the install" summary="2 keys set" open={false} onOpenChange={onOpenChange}>
        <span>Provider key</span>
      </InstallCard>,
    )
    const button = screen.getByRole('button', { name: /^Models for the install/ })
    expect(button).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(button)
    expect(onOpenChange).toHaveBeenCalledWith(true)
  })

  it('is not drawn on a workspace card', () => {
    render(
      <SettingsCard alwaysOpen title="Auto Live">
        <span>A row</span>
      </SettingsCard>,
    )
    expect(screen.queryByTestId('install-chip')).toBeNull()
    expect(screen.queryByText('For the whole install')).toBeNull()
  })
})
