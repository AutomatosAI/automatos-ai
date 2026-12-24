/** A part of the page fetched apart from it: its place is held, a part fetched ahead is drawn at once, and a failure can be tried again. */
import { act, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { lazyPart, usePreloadWhenIdle } from '../lazy-part'

const Greeting = ({ name }: { name: string }) => <p>Hello {name}</p>
const Waiting = () => <p>On its way</p>

beforeEach(() => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
})
afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('a part of the page fetched apart from it', () => {
  it('is fetched when it is first drawn, with the placeholder in its place until then', async () => {
    const load = vi.fn(async () => Greeting)
    const Part = lazyPart(load, Waiting)
    expect(load).not.toHaveBeenCalled()

    render(<Part name="Ana" />)
    expect(screen.getByText('On its way')).toBeInTheDocument()
    expect(await screen.findByText('Hello Ana')).toBeInTheDocument()
    expect(screen.queryByText('On its way')).toBeNull()
  })

  it('that was fetched ahead is drawn at once', async () => {
    const load = vi.fn(async () => Greeting)
    const Part = lazyPart(load, Waiting)
    await act(async () => Part.preload())

    render(<Part name="Ana" />)
    expect(screen.getByText('Hello Ana')).toBeInTheDocument()
    expect(load).toHaveBeenCalledTimes(1)
  })

  it('that cannot be fetched says so in its own place, and Try again fetches it', async () => {
    const load = vi.fn(async () => Greeting).mockRejectedValueOnce(new Error('offline'))
    const Part = lazyPart(load, Waiting)
    render(<Part name="Ana" />)

    expect(await screen.findByRole('alert')).toHaveTextContent('This part of the page could not be loaded.')
    expect(screen.queryByRole('button', { name: 'Close' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Hello Ana')).toBeInTheDocument()
  })

  it('that cannot be fetched can still be closed, where the part holds the way out', async () => {
    const onClose = vi.fn()
    const Panel = ({ onClose: leave }: { onClose: () => void }) => <button onClick={leave}>Leave</button>
    const load = vi.fn(async () => Panel).mockRejectedValue(new Error('offline'))
    const Part = lazyPart(load, Waiting, (props) => props.onClose())
    render(<Part onClose={onClose} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Close' }))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('that could not be fetched ahead is fetched when it is drawn', async () => {
    const load = vi.fn(async () => Greeting).mockRejectedValueOnce(new Error('offline'))
    const Part = lazyPart(load, Waiting)
    await act(async () => Part.preload())

    render(<Part name="Ana" />)
    expect(await screen.findByText('Hello Ana')).toBeInTheDocument()
  })
})

describe('fetching a part when the browser is idle', () => {
  it('asks the browser for an idle moment, and takes the request back when the page goes', () => {
    const request = vi.fn((_callback: () => void) => 7)
    const cancel = vi.fn()
    vi.stubGlobal('requestIdleCallback', request)
    vi.stubGlobal('cancelIdleCallback', cancel)
    const preload = vi.fn()

    const { unmount } = renderHook(() => usePreloadWhenIdle(preload, true))
    expect(preload).not.toHaveBeenCalled()
    request.mock.calls[0][0]()
    expect(preload).toHaveBeenCalledTimes(1)
    unmount()
    expect(cancel).toHaveBeenCalledWith(7)
  })

  it('waits a moment in a browser that cannot say, and does nothing where the part is not wanted', () => {
    vi.useFakeTimers()
    const wanted = vi.fn()
    const unwanted = vi.fn()
    renderHook(() => usePreloadWhenIdle(wanted, true))
    renderHook(() => usePreloadWhenIdle(unwanted, false))
    expect(wanted).not.toHaveBeenCalled()
    vi.runAllTimers()
    expect(wanted).toHaveBeenCalledTimes(1)
    expect(unwanted).not.toHaveBeenCalled()
  })
})
