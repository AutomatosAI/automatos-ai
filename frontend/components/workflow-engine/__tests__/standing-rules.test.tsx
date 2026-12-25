import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, screen, waitFor } from '@testing-library/react'

import type { StandingRules as Rules } from '@/types/workflows'
import { scopeOf } from '../new-rule-dialog'
import { StandingRules } from '../standing-rules'
import { show } from './stand-ins'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => true }))

const RULES: Rules = {
  may: true,
  rules: [
    { id: 'r1', name: 'small-fixes', check: 'github.merge', covers: 'Merge a pull request, if repo is acme/shop. It does not look at number', reason: 'Small and safe', on: true, ends_at: '2027-01-24T10:00:00Z',
      turned_on_at: '2026-12-25T10:00:00Z', turned_on_by: 'Sam', counts_for_nothing: null, turned_off_at: null, turned_off_by: null },
    { id: 'r2', name: 'old', check: 'github.merge', covers: 'Merge', reason: 'Then', on: false, ends_at: '2027-01-24T10:00:00Z', turned_on_at: '2026-12-01T10:00:00Z', turned_on_by: 'Sam', counts_for_nothing: null,
      turned_off_at: '2026-12-02T10:00:00Z', turned_off_by: 'Kim' },
  ],
  checks: [{ name: 'github.merge', title: 'Merge a pull request', takes: [{ name: 'repo', label: 'repo', kind: 'text', says: 'text' }, { name: 'number', label: 'number', kind: 'number', says: 'a number' }] }],
}

/** The API, which gives ``rules`` and keeps what is sent. */
function answer(rules: Rules) {
  request.mockImplementation((_path: string, options?: { method?: string }) => Promise.resolve(options?.method === 'POST' ? { id: 'new' } : rules))
}
const sent = () => request.mock.calls.filter(([, options]) => options?.method === 'POST').map(([path, options]) => [path, JSON.parse(options.body)])

describe('Standing rules (PRD-320 US-304)', () => {
  beforeEach(() => request.mockReset())

  it('says what each covers, who turned it on and why, and turns one off', async () => {
    answer(RULES)
    const { container } = show(<StandingRules />)
    await screen.findByText('small-fixes')
    expect(container.textContent).toContain('Says yes to: Merge a pull request, if repo is acme/shop. It does not look at number')
    expect(container.textContent).toContain('because: Small and safe')
    expect(container.textContent).toContain('Turned off by Kim')
    expect(screen.queryByRole('button', { name: 'Turn off old' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Turn off small-fixes' }))
    await waitFor(() => expect(sent()).toEqual([['/api/workflow-rules/r1/turn-off', {}]]))
  })

  it('says when one that is on counts for nothing, and still turns it off', async () => {
    answer({ ...RULES, rules: [{ ...RULES.rules[0], counts_for_nothing: 'Whoever turned it on may not make this change themselves any more' }] })
    const { container } = show(<StandingRules />)
    await screen.findByText('small-fixes')
    expect(container.textContent).toContain('On, but it counts for nothing: Whoever turned it on may not')
    expect(container.textContent).not.toContain('On until')
    expect(screen.getByRole('button', { name: 'Turn off small-fixes' })).toBeTruthy()
  })

  it.each([['Yes', true], ['no', false]])('takes %s for an input that is yes or no', (typed, value) => {
    expect(scopeOf([{ name: 'force', label: 'force', kind: 'yes/no', says: 'yes or no' }], { force: typed })).toEqual({ force: [value] })
  })

  it('refuses any other word for one, and a choice that is not there', () => {
    expect(() => scopeOf([{ name: 'force', label: 'force', kind: 'yes/no', says: 'yes or no' }], { force: 'true' })).toThrow('force is yes or no.')
    expect(() => scopeOf([{ name: 'size', label: 'size', kind: { one_of: ['small', 'big'] }, says: 'small or big' }], { size: 'huge' })).toThrow('size is one of: small, big.')
  })

  it('offers nothing to turn on or off to somebody who may not', async () => {
    answer({ ...RULES, may: false })
    show(<StandingRules />)
    await screen.findByText('small-fixes')
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('is not there when there is no rule and nothing to do', async () => {
    answer({ ...RULES, may: false, rules: [] })
    const { container } = show(<StandingRules />)
    await waitFor(() => expect(request).toHaveBeenCalled())
    expect(container.textContent).toBe('')
  })

  it('turns one on for the values that are typed, each of its own kind', async () => {
    answer({ ...RULES, rules: [] })
    show(<StandingRules />)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn one on' }))
    const type = (label: string | RegExp, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
    type('Name', 'small-fixes')
    type('The change it says yes to', 'github.merge')
    type(/Why nobody/, 'Small and safe')
    expect(screen.getByRole('button', { name: 'Turn it on' })).toHaveProperty('disabled', true)
    type('number', 'twelve')
    fireEvent.click(screen.getByRole('button', { name: 'Turn it on' }))
    expect(screen.getByRole('alert').textContent).toContain('number has to be a number')
    type('number', '12\n13')
    fireEvent.click(screen.getByRole('button', { name: 'Turn it on' }))
    await waitFor(() => expect(sent()).toHaveLength(1))
    expect(sent()[0]).toEqual(['/api/workflow-rules', expect.objectContaining({ name: 'small-fixes', check: 'github.merge', only_for: { number: [12, 13] }, reason: 'Small and safe' })])
  })
})
