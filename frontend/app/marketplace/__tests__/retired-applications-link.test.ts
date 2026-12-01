// @vitest-environment node
/**
 * PRD-286 Wave 2 (D1) — the Applications tab left the Marketplace for Tools & Integrations. An old
 * link (`/marketplace?tab=tools`, `&item=<slug>`) is sent there by the /marketplace server page
 * before anything renders: `/tools`, or `/tools?app=<slug>`. Every other link opens the Marketplace
 * as before.
 */
import { readFileSync } from 'fs'
import path from 'path'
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
import { retiredTabTarget } from '@/components/marketplace/category-tabs'
import { isPublicPath } from '@/lib/public-routes'

const FRONTEND = path.resolve(__dirname, '..', '..', '..')
/** Every place that sets where Clerk lands a person after sign-in. */
const SIGN_IN_SURFACES = ['app/sign-in/[[...rest]]/page.tsx', 'app/sso-callback/page.tsx', 'components/providers.tsx']

type Params = Record<string, string | string[] | undefined>

async function open(params: Params) {
  return Page({ searchParams: Promise.resolve(params) })
}

// Braces matter: `mockClear()` returns the mock, and a function returned from `beforeEach` is run
// as that test's teardown, which would call the redirect with nothing and throw.
beforeEach(() => {
  redirectMock.mockClear()
})

describe('retiredTabTarget', () => {
  it.each([
    ['tools', null, '/tools'],
    ['tools', 'github', '/tools?app=github'],
    ['TOOLS', ' GitHub ', '/tools?app=github'],
    ['Applications', 'gmail', '/tools?app=gmail'],
    ['tools', 'a'.repeat(257), '/tools'],
  ])('?tab=%s&item=%s goes to %s', (tab, item, target) => {
    expect(retiredTabTarget(tab, item)).toBe(target)
  })

  it.each([['agents'], ['themes'], ['plugins'], [''], [null]])('?tab=%s stays on the Marketplace', (tab) => {
    expect(retiredTabTarget(tab, 'github')).toBeNull()
  })
})

describe('/marketplace', () => {
  it('sends an old Applications link to that app on Tools & Integrations', async () => {
    await expect(open({ tab: 'tools', item: 'github', add: '1' })).rejects.toThrow('NEXT_REDIRECT')
    expect(redirectMock).toHaveBeenCalledWith('/tools?app=github')
  })

  it('sends an old Applications tab link to Tools & Integrations', async () => {
    await expect(open({ tab: 'tools' })).rejects.toThrow('NEXT_REDIRECT')
    expect(redirectMock).toHaveBeenCalledWith('/tools')
  })

  it('reads the first value when a parameter repeats', async () => {
    await expect(open({ tab: ['tools', 'agents'], item: ['notion', 'x'] })).rejects.toThrow('NEXT_REDIRECT')
    expect(redirectMock).toHaveBeenCalledWith('/tools?app=notion')
  })

  it.each([[{}], [{ tab: 'agents', item: '7' }], [{ tab: 'skills', item: 'pdf', add: '1' }]])(
    'opens the Marketplace for any other link: %o',
    async (params) => {
      expect(await open(params)).toBeTruthy()
      expect(redirectMock).not.toHaveBeenCalled()
    },
  )
})

describe('a signed-out visitor who opens an old link comes back to the app after sign-in', () => {
  it('/marketplace is public and /tools is not, so the middleware asks for sign-in with the /tools URL', () => {
    expect(isPublicPath('/marketplace')).toBe(true)
    expect(isPublicPath('/tools')).toBe(false)
  })

  it('sets no force redirect, so Clerk takes the sign-in link’s redirect_url ahead of the "/" fallbacks', () => {
    SIGN_IN_SURFACES.forEach((file) => {
      expect(readFileSync(path.join(FRONTEND, file), 'utf8')).not.toMatch(/ForceRedirectUrl|FORCE_REDIRECT_URL/)
    })
  })
})
