// @vitest-environment node
import { afterEach, describe, expect, it, vi } from 'vitest'

const redirectMock = vi.hoisted(() => vi.fn())

vi.mock('next/navigation', () => ({
  redirect: redirectMock,
}))

import SignInCatchAllPage from '@/app/auth/signin/[[...rest]]/page'
import SignUpCatchAllPage from '@/app/auth/signup/[[...rest]]/page'

afterEach(() => {
  redirectMock.mockClear()
})

describe('legacy auth catch-all redirect pages', () => {
  describe.each([
    { name: 'SignInCatchAllPage', Page: SignInCatchAllPage, target: '/sign-in' },
    { name: 'SignUpCatchAllPage', Page: SignUpCatchAllPage, target: '/sign-up' },
  ])('$name', ({ Page, target }) => {
    it('redirects without a trailing question mark when searchParams is empty', async () => {
      await Page({
        params: Promise.resolve({}),
        searchParams: Promise.resolve({}),
      })
      expect(redirectMock).toHaveBeenCalledWith(target)
    })

    it('forwards return_to and redirect_url query parameters', async () => {
      await Page({
        params: Promise.resolve({}),
        searchParams: Promise.resolve({
          return_to: '/chat?tab=files',
          redirect_url: 'https://app.example.test/dashboard',
        }),
      })
      expect(redirectMock).toHaveBeenCalledWith(
        `${target}?return_to=%2Fchat%3Ftab%3Dfiles&redirect_url=https%3A%2F%2Fapp.example.test%2Fdashboard`,
      )
    })

    it('preserves repeated query keys and skips undefined values', async () => {
      await Page({
        params: Promise.resolve({}),
        searchParams: Promise.resolve({
          tag: ['alpha', 'beta'],
          ignored: undefined,
          empty: '',
        }),
      })
      expect(redirectMock).toHaveBeenCalledWith(`${target}?tag=alpha&tag=beta&empty=`)
    })

    it('forwards catch-all rest segments alongside query parameters', async () => {
      await Page({
        params: Promise.resolve({ rest: ['factor-one', 'verify'] }),
        searchParams: Promise.resolve({ return_to: '/settings' }),
      })
      expect(redirectMock).toHaveBeenCalledWith(`${target}/factor-one/verify?return_to=%2Fsettings`)
    })
  })
})
