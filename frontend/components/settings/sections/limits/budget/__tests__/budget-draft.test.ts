/** PRD-307 §10.1 — what the spending limit's boxes read as, and what a save would send. */
import { describe, expect, it } from 'vitest'

import { amountOf, budgetForm } from '../budget-draft'
import { budget } from './budget-fixture'

describe('amountOf', () => {
  it.each([['', null], ['  ', null], ['25', 25], [' 25.5 ', 25.5], ['0.01', 0.01], ['1000000', 1_000_000]])('reads %j as %j', (text, amount) => {
    expect(amountOf(text)).toBe(amount)
  })

  it.each(['0', '0.00', '-5', '1.234', '1e3', '1000000.01', 'ten', '1,000', '.5', 'Infinity'])('does not read %j as a limit', (text) => {
    expect(amountOf(text)).toBeUndefined()
  })
})

describe('budgetForm', () => {
  it('shows what was read, and is not dirty', () => {
    const form = budgetForm(budget({ daily_limit_usd: 25.5 }), {})
    expect(form).toMatchObject({ daily: '25.5', monthly: '', hardStop: true, hasLimit: true, dirty: false })
  })

  it('sends both limits, so an empty box removes one', () => {
    const form = budgetForm(budget({ daily_limit_usd: 25, monthly_limit_usd: 300 }), { daily: '' })
    expect(form.dirty).toBe(true)
    expect(form.change).toEqual({ daily_limit_usd: null, monthly_limit_usd: 300, hard_stop: true })
  })

  it('retyping the same amount another way is no change', () => {
    expect(budgetForm(budget({ daily_limit_usd: 25 }), { daily: '25.00' }).dirty).toBe(false)
  })

  it('stop or warn is a change only while there is a limit', () => {
    expect(budgetForm(budget(), { hardStop: false }).dirty).toBe(false)
    expect(budgetForm(budget({ monthly_limit_usd: 9 }), { hardStop: false }).dirty).toBe(true)
  })

  it.each([
    ['30', '20', true], ['20', '20', false], ['5', '100', false], ['30', '', false], ['', '20', false], ['ten', '20', false],
  ])('a daily limit of %j and a monthly one of %j: the monthly is reached first is %s', (daily, monthly, first) => {
    expect(budgetForm(budget(), { daily, monthly }).monthlyFirst).toBe(first)
  })

  it('has nothing to send while an amount does not read, and stays dirty', () => {
    expect(budgetForm(budget(), { daily: 'ten' })).toMatchObject({ change: null, dirty: true })
  })
})
