// @vitest-environment node
/**
 * PRD-287 (D4) — the LLMs tab left the Marketplace for Settings → Models. An old link
 * (`/marketplace?tab=llms`, `&item=<key>`) is sent there by the /marketplace server page before
 * anything renders: `/settings/models`, or `/settings/models?model=<key>` (PRD-293 §4.3). It rides the
 * same mechanism as the retired Applications links (retiredTabTarget, retired-applications-link.test.ts).
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { redirectMock } = vi.hoisted(() => ({
  redirectMock: vi.fn((to: string) => {
    throw Object.assign(new Error('NEXT_REDIRECT'), { to })
  }),
}))

vi.mock('next/navigation', () => ({ redirect: redirectMock }))
vi.mock('next/headers', () => ({ headers: async () => new Headers() }))
vi.mock('@/lib/marketplace/share-card-read', () => ({ marketplaceMetadata: vi.fn() }))
vi.mock('@/components/marketplace/public/marketplace-page', () => ({ MarketplacePage: () => null }))

import Page from '@/app/marketplace/page'
import { CATEGORY_TABS, PUBLIC_ITEM_TABS, publicReadOfTab, retiredTabTarget } from '@/components/marketplace/category-tabs'
import { PUBLIC_MARKETPLACE_TYPES } from '@/lib/marketplace/public-items'
import { isPublicPath } from '@/lib/public-routes'

type Params = Record<string, string | string[] | undefined>

const OPUS_ROUTE = 'anthropic:claude-opus'

async function open(params: Params) {
  return Page({ searchParams: Promise.resolve(params) })
}

// Braces matter: a function returned from `beforeEach` runs as that test's teardown.
beforeEach(() => {
  redirectMock.mockClear()
})

describe('retiredTabTarget for an old LLMs link', () => {
  it.each([
    ['llms', null, '/settings/models'],
    ['LLMs', '', '/settings/models'],
    ['llms', ` ${OPUS_ROUTE} `, '/settings/models?model=anthropic%3Aclaude-opus'],
    ['llms', 'openrouter:meta-llama/llama-3.1-70b:free', '/settings/models?model=openrouter%3Ameta-llama%2Fllama-3.1-70b%3Afree'],
    ['llms', 'a'.repeat(257), '/settings/models'],
  ])('?tab=%s&item=%s goes to %s', (tab, item, target) => {
    expect(retiredTabTarget(tab, item)).toBe(target)
  })

  it('carries a key with characters of its own as one encoded value, never as more parameters', () => {
    const target = retiredTabTarget('llms', 'x&tab=billing#y')
    expect(target?.split('?')[0]).toBe('/settings/models')
    expect(target).not.toContain('#')
    const query = new URLSearchParams(target?.split('?')[1])
    expect(query.getAll('tab')).toEqual([])
    expect(query.getAll('model')).toEqual(['x&tab=billing#y'])
  })
})

describe('/marketplace', () => {
  it('sends an old LLMs link to that model on Settings → Models', async () => {
    await expect(open({ tab: 'llms', item: OPUS_ROUTE, add: '1' })).rejects.toThrow('NEXT_REDIRECT')
    expect(redirectMock).toHaveBeenCalledWith('/settings/models?model=anthropic%3Aclaude-opus')
  })

  it('sends an old LLMs tab link to Settings → Models', async () => {
    await expect(open({ tab: 'llms' })).rejects.toThrow('NEXT_REDIRECT')
    expect(redirectMock).toHaveBeenCalledWith('/settings/models')
  })
})

describe('a signed-out visitor who opens an old LLMs link', () => {
  it('/marketplace is public and /settings is not, so the middleware asks for sign-in with the /settings URL', () => {
    expect(isPublicPath('/marketplace')).toBe(true)
    expect(isPublicPath('/settings')).toBe(false)
  })
})

describe('the Marketplace has no LLMs tab', () => {
  it('lists no LLMs tab, no public LLMs read and no LLMs public type', () => {
    expect(CATEGORY_TABS.map((tab) => tab.value)).not.toContain('llms')
    expect(PUBLIC_ITEM_TABS.map((tab) => tab.tab)).not.toContain('llms')
    expect(publicReadOfTab('llms')).toBeNull()
    expect(PUBLIC_MARKETPLACE_TYPES as readonly string[]).not.toContain('llms')
  })
})
