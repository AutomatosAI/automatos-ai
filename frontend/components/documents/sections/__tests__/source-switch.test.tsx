/** The Schema Browser and Audit History show the database source that is open, however late another one's answer comes. */
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ default: { request }, apiClient: { request } }))

import { AuditHistory } from '../audit-history'
import { SchemaBrowser } from '../schema-browser'

/** Answers by source, given when the test says so. */
function answers() {
  const waiting = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>()
  const read = (source: number) => new Promise<any>((resolve, reject) => { waiting.set(source, { resolve, reject }) })
  return { read, of: (source: number) => waiting.get(source)! }
}

beforeEach(() => { request.mockReset() })  // braces: vitest calls a function given back as this hook's clean-up
afterEach(cleanup)

describe('switching the database source while the first one is slow', () => {
  it('keeps the schema of the source that is open', async () => {
    const { read, of } = answers()
    const { rerender } = render(<SchemaBrowser sourceId={1} getSchemaMetadata={read} />)
    rerender(<SchemaBrowser sourceId={2} getSchemaMetadata={read} />)

    await act(async () => of(1).resolve({ tables: [{ name: 'orders' }] }))
    expect(screen.getByText('Loading schema...')).toBeInTheDocument()
    await act(async () => of(2).resolve({ tables: [{ name: 'stock' }] }))
    expect(screen.getByText('stock')).toBeInTheDocument()
    expect(screen.queryByText('orders')).toBeNull()
  })

  it("does not show the first source's failure either", async () => {
    const { read, of } = answers()
    const { rerender } = render(<SchemaBrowser sourceId={1} getSchemaMetadata={read} />)
    rerender(<SchemaBrowser sourceId={2} getSchemaMetadata={read} />)

    await act(async () => of(2).resolve({ tables: [{ name: 'stock' }] }))
    await act(async () => of(1).reject(new Error('No answer from orders')))
    expect(screen.getByText('stock')).toBeInTheDocument()
  })

  it('keeps the audit history of the source that is open', async () => {
    const { read, of } = answers()
    request.mockImplementation((path: string) => read(Number(/database\/(\d+)\/audit/.exec(path)![1])))
    const { rerender } = render(<AuditHistory sourceId={1} />)
    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(1))
    rerender(<AuditHistory sourceId={2} />)
    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(2))

    await act(async () => of(2).resolve([{ id: 2, natural_language_query: 'How much stock?', success: true }]))
    await act(async () => of(1).resolve([{ id: 1, natural_language_query: 'How many orders?', success: true }]))
    expect(screen.getByText('How much stock?')).toBeInTheDocument()
    expect(screen.queryByText('How many orders?')).toBeNull()
  })
})
