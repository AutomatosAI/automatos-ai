'use client'

/**
 * PRD-265 W2 — the one case where the browser comes back to Billing from elsewhere.
 *
 * Cards are confirmed in the page and never leave it. A payment method that needs the bank's
 * own page (redirect-based methods only) comes back to `/settings/billing?checkout=return`, or to
 * the older `/settings?tab=billing&checkout=return`, which Settings replaces with the first
 * (PRD-293 §4.3, lib/settings/sections.ts). Billing then says the payment is being confirmed and
 * waits for the plan and the credits to change (`onReturn`, hooks/use-billing-settle.ts). Any
 * `checkout` parameter is then taken out of the address, so a reload says nothing twice.
 */
import { useEffect, useRef } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { toast } from 'sonner'
import { settingsSectionHref } from '@/lib/settings/sections'

export const CHECKOUT_PARAM = 'checkout'
export const CHECKOUT_RETURN = 'return'
export const CHECKOUT_RETURN_TOAST = 'Thanks — your payment is being confirmed. Your plan updates in a moment.'
/** One id, so a second effect pass replaces the toast instead of stacking another. */
const TOAST_ID = 'billing-checkout-return'

/** Mounted by Billing: handles `?checkout=return`, once, and drops `?checkout=`, keeping the other parameters. */
export function useCheckoutReturn(onReturn: () => void): void {
  const router = useRouter()
  const searchParams = useSearchParams()
  const value = searchParams?.get(CHECKOUT_PARAM) ?? null
  const handled = useRef(false)

  useEffect(() => {
    if (value === null || handled.current) return
    handled.current = true
    if (value === CHECKOUT_RETURN) {
      toast.success(CHECKOUT_RETURN_TOAST, { id: TOAST_ID })
      onReturn()
    }
    const params = new URLSearchParams(searchParams?.toString() ?? '')
    params.delete(CHECKOUT_PARAM)
    router.replace(settingsSectionHref('billing', { params: Object.fromEntries(params) }), { scroll: false })
  }, [value, onReturn, router, searchParams])
}
