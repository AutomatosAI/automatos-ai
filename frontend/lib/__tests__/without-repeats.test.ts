/** PRD-315 3.4, 3.8: a list read a part at a time shows each row once. */
import { expect, it } from 'vitest'

import { withoutRepeats } from '../without-repeats'

it('keeps the first of each id, in order', () => {
  const rows = [{ id: 1, part: 1 }, { id: 2, part: 1 }, { id: 2, part: 2 }, { id: 3, part: 2 }]
  expect(withoutRepeats(rows)).toEqual([{ id: 1, part: 1 }, { id: 2, part: 1 }, { id: 3, part: 2 }])
})

it('changes nothing in the list it is given, and takes ids that are words', () => {
  const rows = Object.freeze([{ id: 'a' }, { id: 'b' }])
  expect(withoutRepeats(rows)).toEqual([{ id: 'a' }, { id: 'b' }])
})
