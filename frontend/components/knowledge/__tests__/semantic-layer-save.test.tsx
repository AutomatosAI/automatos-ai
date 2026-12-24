/** A save replaces all the stored definitions, so it waits until this source's own have been read. */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { SemanticLayerBuilder } from '../SemanticLayerBuilder'

const builder = (sourceId: string) => <SemanticLayerBuilder sourceId={sourceId} sourceName="Orders" dialect="postgresql" />
const save = () => screen.getByRole('button', { name: 'Save' })
const definitions = () => screen.getByLabelText('Definitions')

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
})
afterEach(cleanup)

describe('the business definitions of a database', () => {
  it('cannot be saved when they could not be read, until a new read works', async () => {
    api.get.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({ instructions: 'active = paid' })
    render(builder('4'))
    expect(await screen.findByText('Could not load the stored business definitions.')).toBeInTheDocument()
    expect(save()).toBeDisabled()
    // A row added now would be lost to the read that follows.
    expect(screen.getByRole('button', { name: 'Add metric' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Add dimension' })).toBeDisabled()

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(definitions()).toHaveValue('active = paid'))
    expect(save()).toBeEnabled()
  })

  it("does not offer one source's definitions for another whose read failed", async () => {
    api.get.mockResolvedValueOnce({ instructions: 'of four' }).mockRejectedValueOnce(new Error('offline'))
    const { rerender } = render(builder('4'))
    await waitFor(() => expect(save()).toBeEnabled())

    rerender(builder('5'))
    expect(await screen.findByText('Could not load the stored business definitions.')).toBeInTheDocument()
    expect(save()).toBeDisabled()
  })

  it('ignores a read that lands after another source was opened', async () => {
    let answerFour = (_: unknown) => {}
    api.get.mockReturnValueOnce(new Promise((resolve) => { answerFour = resolve })).mockResolvedValueOnce({ instructions: 'of five' })
    const { rerender } = render(builder('4'))
    rerender(builder('5'))
    await waitFor(() => expect(definitions()).toHaveValue('of five'))

    answerFour({ instructions: 'of four' })
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(definitions()).toHaveValue('of five')
  })
})
