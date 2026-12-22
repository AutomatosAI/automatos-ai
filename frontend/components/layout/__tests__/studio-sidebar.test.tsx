/**
 * PRD-180 S2 (F038) — the fabricated sidebar stats are gone.
 *
 * Pins: the sidebar renders no hardcoded telemetry literals (tick 5s,
 * $/dec $0.0027, cache 68%) and no fabricated version string (v0.11). Those were
 * made-up numbers, not real metrics; a lie in the chrome corrodes trust in every
 * real control, so they are deleted (not wired to a placeholder).
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'

vi.mock('next/navigation', () => ({
  usePathname: () => '/command-center',
}))

import { StudioSidebar } from '../studio-sidebar'

afterEach(() => {
  cleanup()
  resetMenu()
})

describe('StudioSidebar — fabricated stats removed (F038)', () => {
  it('renders none of the fabricated telemetry literals', () => {
    const { container } = render(<StudioSidebar />)
    const text = container.textContent ?? ''
    // The exact fabricated values that used to render.
    expect(text).not.toContain('$0.0027')
    expect(text).not.toContain('68%')
    expect(text).not.toMatch(/\btick\b/)
    expect(text).not.toContain('$/dec')
  })

  it('renders no fabricated version string', () => {
    const { container } = render(<StudioSidebar />)
    expect(container.textContent ?? '').not.toContain('v0.11')
  })

  it('no longer exposes a showStats prop path (dead prop removed)', async () => {
    // Source-level guard: the dead `showStats` prop and its stats block are gone.
    const fs = await import('node:fs')
    const path = await import('node:path')
    const src = fs.readFileSync(
      path.resolve(__dirname, '../studio-sidebar.tsx'),
      'utf8',
    )
    expect(src).not.toContain('showStats')
    expect(src).not.toContain('sh-mini-stats')
  })
})

describe('StudioSidebar — mobile drawer navigation & dialog sizing', () => {
  it('invokes onNavigate when clicking navigation, sub-entry, brand, and footer links', () => {
    showMenu(CORE_MENU)
    const onNavigate = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <StudioSidebar onNavigate={onNavigate} />
      </QueryClientProvider>,
    )

    fireEvent.click(screen.getByRole('link', { name: 'Automatos home' }))
    expect(onNavigate).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('link', { name: 'Chat' }))
    expect(onNavigate).toHaveBeenCalledTimes(2)

    fireEvent.click(screen.getByRole('link', { name: /Settings/ }))
    expect(onNavigate).toHaveBeenCalledTimes(3)

    fireEvent.click(screen.getByRole('link', { name: /Docs/ }))
    expect(onNavigate).toHaveBeenCalledTimes(4)
  })

  it('overrides .studio .sh-side inside mobile dialog sheets to full width and 100dvh max-height', async () => {
    const fs = await import('node:fs')
    const path = await import('node:path')
    const css = fs.readFileSync(
      path.resolve(__dirname, '../../../app/globals.css'),
      'utf8',
    )
    const block = css.match(/\.studio \[role="dialog"\] \.sh-side\s*\{[^}]+\}/)?.[0] ?? ''
    expect(block).toContain('width: 100%')
    expect(block).toContain('height: 100%')
    expect(block).toContain('max-height: 100dvh')
    expect(block).toContain('position: static')
  })
})
