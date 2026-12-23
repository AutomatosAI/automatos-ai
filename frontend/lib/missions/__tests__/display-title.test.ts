/** A Mission's short title: its given name, else its goal's first sentence, never the whole brief. */
import { describe, expect, it } from 'vitest'

import { missionDisplayTitle } from '../display-title'

describe('missionDisplayTitle', () => {
  it('is the name the Mission was given', () => {
    expect(missionDisplayTitle('Write the launch post. Then share it.', { name: ' Launch ' })).toBe('Launch')
  })

  it("is the goal's first sentence, cut at 90 characters", () => {
    expect(missionDisplayTitle('Write the launch post. Then share it.', null)).toBe('Write the launch post')
    expect(missionDisplayTitle('a'.repeat(200))).toBe(`${'a'.repeat(90)}…`)
  })

  it('does not stop at a full stop near the start', () => {
    expect(missionDisplayTitle('Ask Dr. Example about the plan')).toBe('Ask Dr. Example about the plan')
  })
})
