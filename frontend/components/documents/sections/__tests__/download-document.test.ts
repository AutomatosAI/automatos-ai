/** A download clicks a link to the file: a new tab opened this long after the click can be refused, with nothing said. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('@/lib/api-client', () => ({ default: { getAuthHeaders: async () => ({}), getBaseUrl: () => 'https://api.example.com' } }))

import { downloadDocument } from '../download-document'

const clicked: Array<{ href: string; name: string }> = []

beforeEach(() => {
  clicked.length = 0
  toastError.mockReset()
  vi.spyOn(HTMLElement.prototype, 'click').mockImplementation(function click(this: HTMLElement) {
    const { href, download } = this as HTMLAnchorElement
    clicked.push({ href, name: download })
  })
  vi.spyOn(window, 'open').mockReturnValue(null)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('downloading a document', () => {
  it('follows the signed link without a new tab', async () => {
    const answer = new Response(JSON.stringify({ url: 'https://files.example.com/terms.pdf?signed' }), { headers: { 'content-type': 'application/json' } })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(answer))
    await downloadDocument(7, 'terms.pdf')
    expect(clicked).toEqual([{ href: 'https://files.example.com/terms.pdf?signed', name: 'terms.pdf' }])
    expect(window.open).not.toHaveBeenCalled()
    expect(document.querySelector('a')).toBeNull()
  })

  it('says when it failed', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 404 })))
    await downloadDocument(7, 'terms.pdf')
    expect(clicked).toEqual([])
    expect(toastError).toHaveBeenCalledWith('Failed to download document')
  })
})
