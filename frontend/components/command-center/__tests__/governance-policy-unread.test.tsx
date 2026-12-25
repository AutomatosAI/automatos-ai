/**
 * The policy and budget forms before what is saved now has been read. Saving sends the whole form, so a form still on
 * its defaults must not be saved: while the read is under way, or once it failed, nothing in it can be chosen or
 * saved, and a failed read says so and offers Retry.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'

const hooks = vi.hoisted(() => ({
  policy: vi.fn(),
  budget: vi.fn(),
  updatePolicy: vi.fn().mockResolvedValue({}),
  updateBudget: vi.fn().mockResolvedValue({}),
}))

vi.mock('@/hooks/use-governance', () => ({
  usePolicy: () => hooks.policy(),
  useBudget: () => hooks.budget(),
  useGovernanceStatus: () => ({ data: undefined }),
  useUpdatePolicy: () => ({ isLoading: false, mutateAsync: hooks.updatePolicy }),
  useUpdateBudget: () => ({ isLoading: false, mutateAsync: hooks.updateBudget }),
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { PolicyPane } from '../governance/policy-pane'

const POLICY = { posture: 'strict', agents_inherit_admin: true, route_overrides: { publish: 'ask' } }
const BUDGET = { max_cost_usd: 25, max_total_tokens: null, window: 'month' }

const read = (data: unknown) => ({ data, isError: false, refetch: vi.fn() })
const failed = () => ({ data: undefined, isError: true, refetch: vi.fn() })
const save = (what: string) => screen.getByRole('button', { name: `Save ${what}` })

beforeEach(() => {
  vi.clearAllMocks()
})

/** Nothing is marked as the workspace's posture, and neither form can be saved. */
function expectNothingToSave() {
  for (const posture of screen.getAllByRole('radio')) expect(posture).not.toBeChecked()
  expect(save('policy')).toBeDisabled()
  expect(save('budget')).toBeDisabled()
  fireEvent.click(save('policy'))
  fireEvent.click(save('budget'))
  expect(hooks.updatePolicy).not.toHaveBeenCalled()
  expect(hooks.updateBudget).not.toHaveBeenCalled()
}

describe('PolicyPane before the saved settings are read', () => {
  it('marks no posture and saves nothing while they load', () => {
    hooks.policy.mockReturnValue(read(undefined))
    hooks.budget.mockReturnValue(read(undefined))
    render(<PolicyPane />)
    expectNothingToSave()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('says a read that failed, saves nothing, and Retry reads that one again', () => {
    const policy = failed()
    const budget = failed()
    hooks.policy.mockReturnValue(policy)
    hooks.budget.mockReturnValue(budget)
    render(<PolicyPane />)
    expectNothingToSave()
    const [forPolicy, forBudget] = screen.getAllByRole('alert')
    expect(forPolicy).toHaveTextContent('Couldn’t load the policy.')
    expect(forBudget).toHaveTextContent('Couldn’t load the budget.')
    fireEvent.click(within(forPolicy).getByRole('button', { name: 'Retry' }))
    expect(policy.refetch).toHaveBeenCalledTimes(1)
    expect(budget.refetch).not.toHaveBeenCalled()
  })

  it('shows and saves what is stored once it is read, a budget that failed leaving the policy usable', () => {
    const policy = read(POLICY)
    const budget = failed()
    hooks.policy.mockReturnValue(policy)
    hooks.budget.mockReturnValue(budget)
    render(<PolicyPane />)
    expect(screen.getByRole('radio', { name: /Strict/ })).toBeChecked()
    expect(save('budget')).toBeDisabled()
    fireEvent.click(save('policy'))
    expect(hooks.updatePolicy).toHaveBeenCalledWith(POLICY)
  })

  it('keeps the form usable when only a later re-read fails', () => {
    const policy = { ...read(POLICY), isError: true }
    const budget = { ...read(BUDGET), isError: true }
    hooks.policy.mockReturnValue(policy)
    hooks.budget.mockReturnValue(budget)
    render(<PolicyPane />)
    expect(screen.queryByRole('alert')).toBeNull()
    fireEvent.click(save('budget'))
    expect(hooks.updateBudget).toHaveBeenCalledWith({ max_cost_usd: 25, window: 'month' })
  })
})
