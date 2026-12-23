/**
 * PRD-286 US-101 — the sign-in window reports the backend's answer, not the redirect's.
 *
 * The callback page asks `POST /api/composio/connect/{app}/callback`, which settles
 * the connection from Composio's own record, and posts `COMPOSIO_CONNECTED` to the
 * window that opened it with `connected: true` only when the route's `outcome` is
 * `connected`, and `connected: false` only when it is `ended`. A sign-in still
 * under way, or one the backend could not settle, posts nothing: the window just
 * closes and the opener refetches. Before, `|| !!connected` (the app name in the
 * query) made every callback a success. Nothing from the redirect's query is sent.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, waitFor } from '@testing-library/react'

const nav = vi.hoisted(() => ({ search: '', push: vi.fn() }))
const api = vi.hoisted(() => ({ post: vi.fn() }))

vi.mock('next/navigation', () => ({
  useSearchParams: () => new URLSearchParams(nav.search),
  useRouter: () => ({ push: nav.push }),
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import ComposioCallbackPage from '@/app/tools/callback/page'

describe('the Composio callback page (PRD-286 US-101)', () => {
  let opener: { postMessage: ReturnType<typeof vi.fn> }
  let closeSpy: ReturnType<typeof vi.spyOn>

  beforeEach(() => {
    nav.search = ''
    nav.push.mockReset()
    api.post.mockReset()
    opener = { postMessage: vi.fn() }
    Object.defineProperty(window, 'opener', { value: opener, configurable: true, writable: true })
    closeSpy = vi.spyOn(window, 'close').mockImplementation(() => undefined)
  })

  afterEach(() => {
    cleanup()
    Object.defineProperty(window, 'opener', { value: null, configurable: true, writable: true })
    vi.restoreAllMocks()
  })

  async function posted() {
    await waitFor(() => expect(opener.postMessage).toHaveBeenCalledTimes(1))
    return opener.postMessage.mock.calls[0]
  }

  /** The window closed without posting anything: the opener's close/focus refetch settles it. */
  async function closedSilently() {
    await waitFor(() => expect(closeSpy).toHaveBeenCalled())
    expect(opener.postMessage).not.toHaveBeenCalled()
  }

  it('reports connected when the route answered connected', async () => {
    nav.search = 'connected=gmail'
    api.post.mockResolvedValueOnce({ status: 'success', app_name: 'GMAIL', connected: true, outcome: 'connected' })
    render(<ComposioCallbackPage />)

    const [message, origin] = await posted()
    expect(message).toEqual({ type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true })
    expect(origin).toBe(window.location.origin)
    expect(api.post).toHaveBeenCalledWith('/api/composio/connect/GMAIL/callback')
    expect(closeSpy).toHaveBeenCalled()
  })

  it('reports not connected only when the sign-in ended, whatever the redirect said', async () => {
    nav.search = 'connected=GMAIL&status=success&connection_id=ca_from_the_redirect'
    api.post.mockResolvedValueOnce({ status: 'success', app_name: 'GMAIL', connected: false, outcome: 'ended' })
    render(<ComposioCallbackPage />)

    const [message] = await posted()
    expect(message).toEqual({ type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: false })
    expect(api.post).toHaveBeenCalledWith('/api/composio/connect/GMAIL/callback')
    expect(api.post.mock.calls[0][0]).not.toContain('?')
  })

  it('posts nothing and closes while the sign-in is still under way', async () => {
    nav.search = 'connected=GMAIL&status=success'
    api.post.mockResolvedValueOnce({ status: 'success', app_name: 'GMAIL', connected: false, outcome: 'pending' })
    render(<ComposioCallbackPage />)

    await closedSilently()
  })

  it('reads only the route\'s outcome, never another field', async () => {
    nav.search = 'connected=GMAIL'
    api.post.mockResolvedValueOnce({ status: 'success', app_name: 'GMAIL', connected: true, connection_status: 'active' })
    render(<ComposioCallbackPage />)

    await closedSilently()
  })

  it('posts nothing and closes when the route could not be reached', async () => {
    nav.search = 'connected=SLACK'
    api.post.mockRejectedValueOnce(new Error('503'))
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    render(<ComposioCallbackPage />)

    await closedSilently()
  })

  // The provider dropped the app name: what the refresh settled may be another app,
  // so no message is posted, whatever it settled; the openers confirm from their own lists.
  it.each([1, 0])('refreshes every pending connection and posts nothing (%i updated)', async (updated) => {
    api.post.mockResolvedValueOnce({ synced: 1, updated, message: `Synced 1 connections, ${updated} updated to active` })
    render(<ComposioCallbackPage />)

    await closedSilently()
    expect(api.post).toHaveBeenCalledWith('/api/tools/refresh-connections')
  })

  it('posts nothing when the refresh could not be reached', async () => {
    api.post.mockRejectedValueOnce(new Error('503'))
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    render(<ComposioCallbackPage />)

    await closedSilently()
  })

  it('without an opener, a refresh goes to /tools', async () => {
    Object.defineProperty(window, 'opener', { value: null, configurable: true, writable: true })
    api.post.mockResolvedValueOnce({ synced: 1, updated: 1, message: 'Synced 1 connections, 1 updated to active' })
    render(<ComposioCallbackPage />)

    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/tools'))
  })

  it.each([
    ['ended', '/tools?connect_app=NOTION&error=connection_failed'],
    ['pending', '/tools?connect_app=NOTION&connect_result=unsettled'],
    ['connected', '/tools?connect_app=NOTION&connect_result=connected'],
  ])('without an opener, a sign-in answered %s goes to %s', async (outcome, path) => {
    Object.defineProperty(window, 'opener', { value: null, configurable: true, writable: true })
    nav.search = 'connected=NOTION'
    api.post.mockResolvedValueOnce({
      status: 'success', app_name: 'NOTION', connected: outcome === 'connected', outcome,
    })
    render(<ComposioCallbackPage />)

    await waitFor(() => expect(nav.push).toHaveBeenCalledWith(path))
  })
})
