/**
 * PRD-301 US-202, US-204 — the Studio look painter paints <html> only while the style is exactly Studio.
 *
 * - Classic and an installed theme (even one drawn on Studio, where useIsStudio() is true): it asks
 *   nothing and sets no property and no attribute on <html>, whatever a server would answer.
 * - Studio: the resolved look's properties for the current tone and its two attributes; a tone change
 *   repaints; switching to Classic takes off everything it set and nothing else.
 * - A look of null sets nothing (plain Studio, globals.css as it is).
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({ style: 'studio' as string, tone: 'light' as string }))
const api = vi.hoisted(() => ({ getResolvedStudioLook: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ style: state.style }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ user: { id: 'user_1' }, isLoaded: true, isSignedIn: true }) }))
vi.mock('next-themes', () => ({ useTheme: () => ({ resolvedTheme: state.tone }) }))

import { STUDIO_LOOK_SCHEMA, type ResolvedStudioLook, type StudioLook } from '@/lib/studio-look/contract'
import { STUDIO_LOOK_VAR_NAMES } from '@/lib/studio-look/safe'
import { deriveStudioTokens, STUDIO_OWN_COLOURS } from '@/lib/studio-look/tokens'
import { LOOK_HEADING_CASE_ATTRIBUTE, LOOK_MOTION_ATTRIBUTE, LOOK_RADIUS, STUDIO_LOOK_ATTRIBUTE_NAMES } from '@/lib/studio-look/values'

import { StudioLookPainter } from '../studio-look-painter'

const INSTALLED_STYLE = 'theme:install:0b7e4c1a-9f3d-4c2e-8a51-3d2f6b7a9c10'
/** An inline style some other code put on <html>: the painter never takes it off. */
const OTHER_PROPERTY = '--someone-else'

const TOKENS = deriveStudioTokens(STUDIO_OWN_COLOURS.light, STUDIO_OWN_COLOURS.dark)
const LOOK: StudioLook = {
  schema: STUDIO_LOOK_SCHEMA,
  preset: 'sharp',
  colours: { ...STUDIO_OWN_COLOURS, tokens: TOKENS },
  fonts: { body: 'geist', heading: 'newsreader', code: 'geist-mono', headingWeight: 600, headingCase: 'uppercase' },
  shape: { radius: 0, borderWidth: 2, shadow: 'offset' },
  density: 'compact',
  motion: 'off',
}

function resolved(look: StudioLook | null): ResolvedStudioLook {
  return {
    schema: STUDIO_LOOK_SCHEMA,
    look,
    sources: { colours: 'workspace', fonts: 'workspace', shape: 'workspace', density: 'mine', motion: 'mine' },
    tokens: look?.colours?.tokens ?? null,
  }
}

function draw() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrap = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<StudioLookPainter />, { wrapper: wrap })
}

const root = () => document.documentElement

/** Every look property and attribute on <html> now. */
function painted(): string[] {
  const vars = STUDIO_LOOK_VAR_NAMES.filter((name) => root().style.getPropertyValue(name) !== '')
  const attributes = STUDIO_LOOK_ATTRIBUTE_NAMES.filter((name) => root().hasAttribute(name))
  return [...vars, ...attributes]
}

beforeEach(() => {
  state.style = 'studio'
  state.tone = 'light'
  api.getResolvedStudioLook.mockResolvedValue(resolved(LOOK))
  root().style.setProperty(OTHER_PROPERTY, '1')
})

afterEach(() => {
  cleanup()
  root().removeAttribute('style')
  STUDIO_LOOK_ATTRIBUTE_NAMES.forEach((name) => root().removeAttribute(name))
  vi.clearAllMocks()
})

describe('no Studio look outside Studio', () => {
  it.each([['classic'], [INSTALLED_STYLE]])('under %s it asks nothing and paints nothing', async (style) => {
    state.style = style
    draw()
    // Give a read the chance to answer, were one made.
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(api.getResolvedStudioLook).not.toHaveBeenCalled()
    expect(painted()).toEqual([])
    expect(root().style.getPropertyValue(OTHER_PROPERTY)).toBe('1')
  })
})

describe('the Studio look under Studio', () => {
  it("paints the tone's tokens, the look's properties and its attributes", async () => {
    draw()
    await waitFor(() => expect(root().style.getPropertyValue('--background')).toBe(TOKENS.light['--background']))
    expect(root().style.getPropertyValue(LOOK_RADIUS)).toBe('0px')
    expect(root().getAttribute(LOOK_MOTION_ATTRIBUTE)).toBe('off')
    expect(root().getAttribute(LOOK_HEADING_CASE_ATTRIBUTE)).toBe('uppercase')
  })

  it('repaints when the tone changes', async () => {
    const { rerender } = draw()
    await waitFor(() => expect(root().style.getPropertyValue('--background')).toBe(TOKENS.light['--background']))
    state.tone = 'dark'
    rerender(<StudioLookPainter />)
    await waitFor(() => expect(root().style.getPropertyValue('--background')).toBe(TOKENS.dark['--background']))
  })

  it('takes off everything it set when the style leaves Studio, and nothing else', async () => {
    const { rerender } = draw()
    await waitFor(() => expect(painted().length).toBeGreaterThan(0))
    state.style = 'classic'
    rerender(<StudioLookPainter />)
    await waitFor(() => expect(painted()).toEqual([]))
    expect(root().style.getPropertyValue(OTHER_PROPERTY)).toBe('1')
  })

  it('sets nothing for a look of null (plain Studio)', async () => {
    api.getResolvedStudioLook.mockResolvedValue(resolved(null))
    draw()
    await waitFor(() => expect(api.getResolvedStudioLook).toHaveBeenCalled())
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(painted()).toEqual([])
  })
})
