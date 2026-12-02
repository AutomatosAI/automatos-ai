/**
 * PRD-286 Wave 5 (US-504) — why an app is under `needs_connecting`, read once. The server sends
 * `reason: "expired"` for an app whose sign-in died at the provider and `"agents"` for an app agents need;
 * an older server sends no reason, and a reason this client does not know reads as one agents need.
 */
import { describe, expect, it } from 'vitest'

import { expiredAppNames, needsConnectingReason } from '../tools/app-types'

describe('needsConnectingReason', () => {
  it('reads "expired" as expired', () => {
    expect(needsConnectingReason({ reason: 'expired' })).toBe('expired')
  })

  it.each([
    ['agents', 'agents'],
    ['no reason', undefined],
    ['null', null],
    ['an unknown reason', 'revoked'],
    ['another case', 'EXPIRED'],
  ])('reads %s as agents', (_label, reason) => {
    expect(needsConnectingReason({ reason })).toBe('agents')
  })
})

describe('expiredAppNames', () => {
  it('names only the expired apps, upper-cased', () => {
    const names = expiredAppNames([
      { app_name: 'gmail', reason: 'expired' },
      { app_name: 'SLACK', reason: 'agents' },
      { app_name: 'NOTION' },
    ])
    expect([...names]).toEqual(['GMAIL'])
  })
})
