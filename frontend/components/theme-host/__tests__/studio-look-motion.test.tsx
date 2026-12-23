/**
 * PRD-301 §4.4 — a Studio look's motion reaches framer-motion: "always" under *reduced* or *off* while the
 * style is exactly Studio, else "user" (the reader's own setting), as the app-wide MotionConfig does.
 */
import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({ applies: true, motion: 'full' as string | null }))
const seen = vi.hoisted(() => ({ reducedMotion: [] as string[] }))

vi.mock('framer-motion', () => ({
  MotionConfig: ({ reducedMotion, children }: { reducedMotion: string; children: unknown }) => {
    seen.reducedMotion.push(reducedMotion)
    return children
  },
}))
vi.mock('@/hooks/use-resolved-studio-look', () => ({
  useStudioLookApplies: () => state.applies,
  useResolvedStudioLook: () => ({ data: state.motion === null ? { look: null } : { look: { motion: state.motion } } }),
}))

import { StudioLookMotion } from '../studio-look-motion'

function lastSeen(): string | undefined {
  render(<StudioLookMotion><span>page</span></StudioLookMotion>)
  return seen.reducedMotion.at(-1)
}

describe('StudioLookMotion', () => {
  beforeEach(() => {
    seen.reducedMotion = []
    state.applies = true
    state.motion = 'full'
  })
  afterEach(cleanup)

  it.each(['reduced', 'off'])('skips framer-motion animations under Studio with motion %s', (motion) => {
    state.motion = motion
    expect(lastSeen()).toBe('always')
  })

  it("keeps the reader's own setting with motion full, and with no look", () => {
    expect(lastSeen()).toBe('user')
    state.motion = null
    expect(lastSeen()).toBe('user')
  })

  it('does nothing outside Studio, whatever a look says', () => {
    state.applies = false
    state.motion = 'off'
    expect(lastSeen()).toBe('user')
  })
})
