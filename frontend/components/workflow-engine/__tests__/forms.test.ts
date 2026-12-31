/** PRD-320: what is typed becomes a value of its kind, and an example's agent becomes one of this workspace's. */
import { describe, expect, it, vi } from 'vitest'

vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-workflows-api', () => ({}))
vi.mock('next/navigation', () => ({ useRouter: () => ({}) }))

import { read } from '../fact-form'
import { withAgent } from '../new-dialog'
import { sayLength } from '../say'
import { sayValue } from '../values'

describe('a typed value', () => {
  it.each([
    ['12.5', 'number', 12.5], ['yes', 'yes/no', true], ['no', 'yes/no', false], [' keep ', 'text', ' keep '],
    ['2', { one_of: [1, 2] }, 2], ['a\n\n b \n', { list_of: 'text' }, ['a', 'b']], ['{"a": 1}', { a: 'number' }, { a: 1 }],
  ])('%j as %j', (typed, kind, value) => expect(read(typed, kind as never, 'It')).toEqual(value))

  it.each([['twelve', 'number'], ['', 'number'], ['tomorrow', 'time'], ['tomorrow', { list_of: 'time' }], ['{a}', { a: 'number' }]])('%j is refused as %j', (typed, kind) =>
    expect(() => read(typed, kind as never, 'It')).toThrow(/^It /))

  it('is a moment with a time zone', () => expect(read('2026-12-25T09:30', 'time', 'It')).toBe(new Date('2026-12-25T09:30').toISOString()))
})

describe('an agent in a file', () => {
  const FILE = 'steps:\n  - id: a\n    agent: Reviewer\n    does: agent: Reviewer\n  - agent: "Reviewer"\n  - agent: Writer\n'

  it('changes in each step that names it, and nowhere else', () =>
    expect(withAgent(FILE, 'Reviewer', 'O\'Neil: "QA" $1')).toBe(
      'steps:\n  - id: a\n    agent: "O\'Neil: \\"QA\\" $1"\n    does: agent: Reviewer\n  - agent: "O\'Neil: \\"QA\\" $1"\n  - agent: Writer\n'))

  it('can be changed again', () => expect(withAgent(withAgent(FILE, 'Reviewer', 'A: b'), 'A: b', 'Reviewer')).toContain('agent: "Reviewer"'))
})

it('says values and lengths in words', () => {
  expect(sayValue({ risk: 'low', seen: ['a', 'b'], safe: true })).toBe('risk: low, seen: a, b, safe: yes')
  expect([sayLength(86_400), sayLength(5_400), sayLength(45)]).toEqual(['1 day', '90 minutes', '45 seconds'])
})
