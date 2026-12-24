/**
 * PRD-315 8.5 — Delete on a blog post asks in the shared dialog, by the post's title, and says where the post goes: it is
 * archived. The hook says a refusal; the question stays open. Both styles draw the same question.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ canEdit: true, remove: vi.fn() }))
vi.mock('@/hooks/use-blogs-api', () => ({
  usePublishPost: () => ({ mutate: vi.fn() }),
  useUnpublishPost: () => ({ mutate: vi.fn() }),
  useDeletePost: () => ({ mutateAsync: world.remove }),
}))
vi.mock('../use-blog-post-pages', () => ({
  useBlogPostPages: () => ({ posts: [{
    id: 'post-1', title: 'Harbour blend', excerpt: null, tags: [], category: null, status: 'published', view_count: 3,
    published_at: '2026-10-19T08:00:00+00:00', created_at: '2026-10-19T08:00:00+00:00', author_name: 'Harbour Roasters',
  }], total: 1, isLoading: false, loadFailed: false, error: null, hasMore: false, isLoadingMore: false, loadMore: vi.fn(), reload: vi.fn() }),
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ canEdit: world.canEdit }) }))
vi.mock('@/components/icons/deliverable-icon', () => ({ DeliverableIcon: () => null }))
vi.mock('../blog-editor', () => ({ BlogEditor: () => null }))

import { DeliverablesBlog } from '../deliverables-blogs'

const TITLE = 'Delete the post Harbour blend?'
const question = () => within(screen.getByRole('alertdialog', { name: TITLE }))

function askToDelete(variant: 'classic' | 'studio') {
  render(<DeliverablesBlog variant={variant} />)
  fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
}

beforeEach(() => {
  world.canEdit = true
  world.remove.mockReset()
})
afterEach(cleanup)

describe.each(['classic', 'studio'] as const)('deleting a blog post, in the %s style', (variant) => {
  it('names the post and says it is archived; Cancel deletes nothing', () => {
    askToDelete(variant)
    expect(screen.getByRole('alertdialog', { name: TITLE })).toHaveTextContent('It moves to Archived')
    fireEvent.click(question().getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(world.remove).not.toHaveBeenCalled()
  })

  it('deletes it once confirmed, and closes', async () => {
    world.remove.mockResolvedValue({ success: true })
    askToDelete(variant)
    fireEvent.click(question().getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(world.remove).toHaveBeenCalledWith('post-1')
  })

  it('stays open when the server refuses', async () => {
    world.remove.mockRejectedValue(new Error('refused'))
    askToDelete(variant)
    fireEvent.click(question().getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(world.remove).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(question().getByRole('button', { name: 'Delete' })).toBeEnabled())
  })
})

describe('someone who may not delete', () => {
  it('finds the button off, with the reason', () => {
    world.canEdit = false
    render(<DeliverablesBlog />)
    expect(screen.getByRole('button', { name: 'Viewers have read-only access' })).toBeDisabled()
  })
})
