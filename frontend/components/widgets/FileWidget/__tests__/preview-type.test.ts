/**
 * The type of a file's preview is worked out without loading the previewer. Every page loads the workspace store (it
 * is cleared at sign-out), so nothing the store imports may bring the previewer's markdown and highlighting libraries.
 */
import { describe, expect, it, vi } from 'vitest'

const previewer = vi.hoisted(() => ({ loaded: false }))
vi.mock('../FilePreview', () => {
  previewer.loaded = true
  return { FilePreview: () => null }
})

import '@/stores/workspace-store'
import { inferPreviewType } from '../preview-type'

describe('the type of a file preview', () => {
  it('is worked out, and the workspace store loaded, without the previewer', () => {
    expect(inferPreviewType('notes.md')).toBe('markdown')
    expect(previewer.loaded).toBe(false)
  })

  it.each([
    ['report', 'application/pdf', 'pdf'],
    ['photo.txt', 'image/png', 'image'],
    ['out/index.HTM', '', 'html'],
    ['table.tsv', '', 'csv'],
    ['main.py', '', 'code'],
    ['LICENSE', '', 'text'],
    [undefined, undefined, 'text'],
  ] as const)('%s with type "%s" is %s', (name, mime, type) => {
    expect(inferPreviewType(name, mime)).toBe(type)
  })
})
