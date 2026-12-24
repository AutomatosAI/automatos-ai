/** A question the database refused: the person reads the reason, never a success with 0 rows. */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn(), info: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ default: { request }, apiClient: { request } }))
vi.mock('sonner', () => ({ toast }))
vi.mock('../SimpleDataVisualization', () => ({ SimpleDataVisualization: () => null }))
// Every choice as a plain button: Radix's list needs a real pointer.
vi.mock('@/components/ui/select', async () => {
  const { createContext, useContext } = await import('react')
  const Choose = createContext<(value: string) => void>(() => {})
  const Plain = ({ children }: { children?: ReactNode }) => <>{children}</>
  return {
    Select: ({ children, onValueChange }: { children: ReactNode; onValueChange: (value: string) => void }) => (
      <Choose.Provider value={onValueChange}>{children}</Choose.Provider>
    ),
    SelectItem: ({ children, value }: { children: ReactNode; value: string }) => {
      const choose = useContext(Choose)
      return <button type="button" onClick={() => choose(value)}>{children}</button>
    },
    SelectContent: Plain,
    SelectTrigger: Plain,
    SelectValue: () => null,
  }
})

import { DatabaseQueryExplorer } from '../DatabaseQueryExplorer'

const ADVICE = 'The server does not offer SSL, and this credential\'s SSL mode is "require". Turn SSL on at the server.'
const REFUSED = { success: false, error: ADVICE, sql: null, data: [], row_count: 0, attempts: 1 }
const ANSWERED = { success: true, sql: 'SELECT count(*) AS n FROM orders', data: [{ n: 41 }], row_count: 1 }

beforeEach(() => {
  request.mockReset()
  Object.values(toast).forEach((said) => said.mockReset())
})
afterEach(cleanup)

describe('asking a database a question', () => {
  async function ask(answer: object) {
    request.mockResolvedValueOnce(answer)
    fireEvent.change(screen.getByPlaceholderText('Ask a question about your data...'), { target: { value: 'How many orders?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled())
  }
  const open = () => render(<DatabaseQueryExplorer selectedSource={{ id: 4 }} sources={[{ id: 4, name: 'Orders' }]} />)

  it('says why it was refused, and shows no result, success or history entry', async () => {
    open()
    await ask(REFUSED)
    expect(screen.getByRole('alert')).toHaveTextContent(ADVICE)
    expect(toast.success).not.toHaveBeenCalled()
    expect(screen.queryByText(/^Results/)).toBeNull()
    expect(screen.queryByText('Recent Queries')).toBeNull()
  })

  it('takes the last answer away when the next question is refused, and the reason away when one is answered', async () => {
    open()
    await ask(ANSWERED)
    expect(screen.getByText('Results (1 rows)')).toBeInTheDocument()
    await ask(REFUSED)
    expect(screen.queryByText(/^Results/)).toBeNull()
    expect(screen.queryByText(ANSWERED.sql)).toBeNull()
    await ask(ANSWERED)
    expect(screen.queryByRole('alert')).toBeNull()
    expect(toast.success).toHaveBeenCalledTimes(2)
  })

  it('takes the reason away when a question asked before the refusal is answered after it', async () => {
    open()
    let refuse = (_: object) => {}
    let answer = (_: object) => {}
    request.mockReturnValueOnce(new Promise((resolve) => { refuse = resolve }))
    request.mockReturnValueOnce(new Promise((resolve) => { answer = resolve }))
    const box = screen.getByPlaceholderText('Ask a question about your data...')
    fireEvent.change(box, { target: { value: 'How many orders?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run' }))
    fireEvent.click(screen.getByText('Try these examples:').nextElementSibling!.firstElementChild!)
    expect(request).toHaveBeenCalledTimes(2)
    refuse(REFUSED)
    expect(await screen.findByRole('alert')).toHaveTextContent(ADVICE)
    answer(ANSWERED)
    expect(await screen.findByText('Results (1 rows)')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('does not keep the ticks of an answer that came while the refused question ran', async () => {
    open()
    let refuse = (_: object) => {}
    request.mockResolvedValueOnce(ANSWERED)
    request.mockReturnValueOnce(new Promise((resolve) => { refuse = resolve }))
    fireEvent.change(screen.getByPlaceholderText('Ask a question about your data...'), { target: { value: 'How many orders?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run' }))
    fireEvent.click(screen.getByText('Try these examples:').nextElementSibling!.firstElementChild!)
    expect(await screen.findByText('Semantic validation passed')).toBeInTheDocument()
    refuse({ ...REFUSED, sql: 'SELECT nope FROM orders' })
    expect(await screen.findByRole('alert')).toHaveTextContent(ADVICE)
    expect(screen.queryByText('Semantic validation passed')).toBeNull()
  })

  it('does not say the checks passed on SQL that failed', async () => {
    open()
    await ask({ ...REFUSED, sql: 'SELECT nope FROM orders', error: 'Validation failed: no column nope' })
    expect(screen.getByRole('alert')).toHaveTextContent('Validation failed: no column nope')
    expect(screen.getByText('SELECT nope FROM orders')).toBeInTheDocument()
    expect(screen.queryByText('Semantic validation passed')).toBeNull()
  })
})
