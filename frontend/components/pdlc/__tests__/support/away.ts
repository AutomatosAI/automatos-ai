import { fireEvent } from '@testing-library/react'
import { vi } from 'vitest'

function look(state: 'hidden' | 'visible') {
  Object.defineProperty(document, 'visibilityState', { configurable: true, value: state })
  fireEvent(document, new Event('visibilitychange'))
}

/** The page's tab goes out of sight, and comes back `ms` later. */
export async function comeBackAfter(ms: number): Promise<void> {
  vi.useFakeTimers({ toFake: ['Date'] })
  look('hidden')
  vi.setSystemTime(Date.now() + ms)
  look('visible')
  vi.useRealTimers()
  Reflect.deleteProperty(document, 'visibilityState')
  await new Promise((resolve) => setTimeout(resolve, 20))
}
