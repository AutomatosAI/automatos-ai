/**
 * What Auto depends on, as a double for the Auto section's tests: the card has its own tests
 * (`components/settings/__tests__/what-auto-depends-on.test.tsx`).
 */
export function WhatAutoDependsOn() {
  return <section data-testid="what-auto-depends-on" />
}

export function useWhatAutoDependsOn() {
  return { cardId: 'depends-on', line: '', readiness: undefined, error: null, clientItems: [] }
}

export function autoCardStart() {
  return 'closed' as const
}
