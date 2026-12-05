/**
 * PRD-293 US-409, §4.5 — a save clears only the edits it sent, form by form and site by site: an edit made to a
 * site while its save was out stays. `clearSent` takes the sent edits of the form it names, as that form holds them.
 */
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { Site } from '@/lib/sites/types'

import { useSiteEdits } from '../use-site-edits'

function aSite(id: string): Site {
  return {
    id, workspace_id: 'w1', type: 'custom', external_id: null, display_name: `Site ${id}`, status: 'active', settings: {},
    capabilities: {
      has_cart: true, has_catalog: false, has_volume_discounts: false, has_customer_records: false,
      has_working_hours_source: false, supports_theme_override: false,
    },
    created_at: '2026-11-01T00:00:00Z', updated_at: '2026-11-01T00:00:00Z',
  }
}

const FIRST = aSite('s1')
const SECOND = aSite('s2')
const DESTINATIONS = [{ platform: 'telegram', chat_id: '-100123' }] as const

describe('useSiteEdits().clearSent', () => {
  it('forgets what was sent and keeps an edit made since, on the form it names only', () => {
    const { result } = renderHook(() => useSiteEdits())
    act(() => {
      result.current.editCartIdle(FIRST, { greeting: 'Sent greeting' })
      result.current.editCartIdle(SECOND, { greeting: 'Other greeting' })
      result.current.editCallback(FIRST, DESTINATIONS)
    })
    const sent = { s1: result.current.edits.cartIdle.s1, s2: result.current.edits.cartIdle.s2 }
    act(() => { result.current.editCartIdle(SECOND, { greeting: 'Typed during the save' }) })

    act(() => { result.current.clearSent('cartIdle', sent) })

    expect(result.current.edits.cartIdle).toEqual({ s2: { greeting: 'Typed during the save' } })
    expect(result.current.edits.callback).toEqual({ s1: DESTINATIONS })
  })

  it('takes only edits of the form it names, as that form holds them', () => {
    const { result } = renderHook(() => useSiteEdits())
    // @ts-expect-error a cart-idle greeting is text, so this is no cart-idle edit
    act(() => { result.current.clearSent('cartIdle', { s1: { greeting: 42 } }) })
    expect(result.current.edits.cartIdle).toEqual({})
  })
})
