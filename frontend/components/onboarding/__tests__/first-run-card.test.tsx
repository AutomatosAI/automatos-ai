/**
 * PRD-315 5.6 — one setup, key or credit card at a time above the chat's message box, the one that blocks the person
 * most first. Each card's own rule for when it speaks is its own test's; here a card is told to speak or to stay
 * quiet, and a quiet one draws what comes after it, as the real ones do.
 */
import { render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

type Speaking = 'key' | 'connect' | 'low'

const state = vi.hoisted(() => ({
  stage: undefined as string | undefined,
  speaking: new Set<string>(),
  nudgeFloats: undefined as boolean | undefined,
}))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', onboarding: { stage: state.stage } } }),
}))
vi.mock('@/components/local/first-run-nudge', () => ({
  FirstRunNudge: ({ floating, otherwise }: { floating?: boolean; otherwise?: ReactNode }) => {
    state.nudgeFloats = floating
    return state.speaking.has('key') ? <p data-testid="card">key</p> : <>{otherwise}</>
  },
}))
vi.mock('../onboarding-connect-cards', () => ({
  OnboardingConnectCards: ({ otherwise }: { otherwise?: ReactNode }) =>
    state.speaking.has('connect') ? <p data-testid="card">connect</p> : <>{otherwise}</>,
}))
vi.mock('../low-credits-banner', () => ({
  LowCreditsBanner: ({ otherwise }: { otherwise?: ReactNode }) =>
    state.speaking.has('low') ? <p data-testid="card">low</p> : <>{otherwise}</>,
}))
vi.mock('../power-up-card', () => ({ PowerUpCard: () => <p data-testid="card">powerup</p> }))
vi.mock('../setup-checklist-card', () => ({ SetupChecklistCard: () => <p data-testid="card">checklist</p> }))
vi.mock('../trial-exhausted-banner', () => ({ TrialExhaustedBanner: () => <p data-testid="card">used up</p> }))

import { CREDITS_EXHAUSTED_CODE } from '@/lib/credits'
import { FirstRunCard } from '../first-run-card'

function cards(stage: string | undefined, speaking: readonly Speaking[], errorCode: string | null = null): string[] {
  state.stage = stage
  state.speaking = new Set(speaking)
  const view = render(<FirstRunCard errorCode={errorCode} />)
  const shown = screen.queryAllByTestId('card').map((card) => card.textContent ?? '')
  view.unmount()
  return shown
}

beforeEach(() => {
  state.nudgeFloats = undefined
})

describe('the first-run card', () => {
  it('puts used-up credits before everything', () => {
    expect(cards('completed', ['key', 'connect', 'low'], CREDITS_EXHAUSTED_CODE)).toEqual(['used up'])
  })

  it('puts a missing model key next, in the flow of the page', () => {
    expect(cards('building', ['key', 'connect', 'low'])).toEqual(['key'])
    expect(state.nudgeFloats).toBe(false)
  })

  it('then what setup waits for: a key of their own, or an app to connect', () => {
    expect(cards('powerup', ['low'])).toEqual(['powerup'])
    expect(cards('building', ['connect', 'low'])).toEqual(['connect'])
  })

  it('then credits running low, and the checklist last, once setup is done', () => {
    expect(cards('completed', ['low'])).toEqual(['low'])
    expect(cards('completed', [])).toEqual(['checklist'])
  })

  it('shows nothing when no card has anything to say', () => {
    expect(cards('building', [])).toEqual([])
    expect(cards(undefined, [])).toEqual([])
  })
})
