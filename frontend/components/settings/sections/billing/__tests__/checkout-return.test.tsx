/**
 * PRD-265 W2 — coming back to /settings/billing?checkout=return (PRD-293 §4.3: an older
 * `/settings?tab=billing&checkout=return` is replaced with it before Billing mounts).
 *
 * Only a redirect-based payment method ever leaves the page (cards never do). On its return
 * Billing says the payment is being confirmed and starts waiting for the plan to change
 * (`onReturn`); any `checkout` parameter (a stale v1 `success` / `cancelled` too) is taken out
 * of Billing's address with router.replace, keeping the others, and a re-render says nothing twice.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { renderHook } from '@testing-library/react'

const { nav, toastMock } = vi.hoisted(() => ({
  nav: { search: '', replace: vi.fn() },
  toastMock: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: nav.replace, push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
  usePathname: () => '/settings/billing',
}))
vi.mock('sonner', () => ({ toast: toastMock }))

import { CHECKOUT_RETURN_TOAST, useCheckoutReturn } from '../use-checkout-return'

const onReturn = vi.fn()

beforeEach(() => {
  nav.search = ''
  nav.replace.mockReset()
  toastMock.success.mockReset()
  onReturn.mockReset()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('the return to Billing (PRD-265 W2)', () => {
  it('checkout=return: says the payment is being confirmed, starts waiting, and drops ?checkout=', () => {
    nav.search = 'checkout=return'
    renderHook(() => useCheckoutReturn(onReturn))

    expect(toastMock.success).toHaveBeenCalledTimes(1)
    expect(toastMock.success).toHaveBeenCalledWith(CHECKOUT_RETURN_TOAST, expect.anything())
    expect(onReturn).toHaveBeenCalledTimes(1)
    expect(nav.replace).toHaveBeenCalledWith('/settings/billing', { scroll: false })
  })

  it('says it once, however often Billing re-renders, and keeps the other parameters', () => {
    nav.search = 'checkout=return&plan=pro'
    const { rerender } = renderHook(() => useCheckoutReturn(onReturn))
    rerender()
    rerender()

    expect(toastMock.success).toHaveBeenCalledTimes(1)
    expect(onReturn).toHaveBeenCalledTimes(1)
    expect(nav.replace).toHaveBeenCalledTimes(1)
    expect(nav.replace).toHaveBeenCalledWith('/settings/billing?plan=pro', { scroll: false })
  })

  it('any other checkout value is only taken out of the address', () => {
    nav.search = 'checkout=success'
    renderHook(() => useCheckoutReturn(onReturn))

    expect(toastMock.success).not.toHaveBeenCalled()
    expect(onReturn).not.toHaveBeenCalled()
    expect(nav.replace).toHaveBeenCalledWith('/settings/billing', { scroll: false })
  })

  it('does nothing on an ordinary visit', () => {
    nav.search = ''
    renderHook(() => useCheckoutReturn(onReturn))

    expect(toastMock.success).not.toHaveBeenCalled()
    expect(onReturn).not.toHaveBeenCalled()
    expect(nav.replace).not.toHaveBeenCalled()
  })
})
