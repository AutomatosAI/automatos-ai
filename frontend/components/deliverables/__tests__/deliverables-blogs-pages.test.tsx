/**
 * The blog list reads a page at a time: Load More adds the next page however many there are,
 * and a read that fails says so instead of "No blog posts yet". Both styles draw the same list.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const TOTAL = 130
const MAX_PER_PAGE = 100
const server = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: server, default: server }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ canEdit: true }) }))
vi.mock('@/components/icons/deliverable-icon', () => ({ DeliverableIcon: () => null }))
vi.mock('../blog-editor', () => ({ BlogEditor: () => null }))

import { toast } from 'sonner'
import { DeliverablesBlog } from '../deliverables-blogs'
import { postsOfPages } from '../use-blog-post-pages'

function blogPost(n: number) {
  return {
    id: `post-${n}`, title: `Post ${n}`, excerpt: null, tags: [], category: null, status: 'published', view_count: 0,
    published_at: '2026-10-19T08:00:00+00:00', created_at: '2026-10-19T08:00:00+00:00', author_name: 'Harbour Roasters',
  }
}

/** GET /api/blog/posts as the server answers it: at most 100 posts a page. */
async function listPosts(path: string) {
  const query = new URL(path, 'http://api.test').searchParams
  const page = Number(query.get('page') ?? 1)
  const perPage = Number(query.get('per_page') ?? 20)
  if (perPage > MAX_PER_PAGE) throw new Error('per_page must be at most 100')
  const total = query.get('status') === 'draft' ? 1 : TOTAL
  const first = (page - 1) * perPage
  const count = Math.max(0, Math.min(perPage, total - first))
  return {
    posts: Array.from({ length: count }, (_, i) => blogPost(first + i + 1)),
    total, page, per_page: perPage, total_pages: Math.ceil(total / perPage),
  }
}

function renderBlog(variant: 'classic' | 'studio' = 'studio') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><DeliverablesBlog variant={variant} /></QueryClientProvider>)
}

// By text, not by role: reading the role of every button in a hundred cards is slow.
const shown = () => screen.queryAllByText(/^Post \d+$/).length

beforeEach(() => {
  server.request.mockReset()
  server.request.mockImplementation(listPosts)
  vi.mocked(toast.error).mockClear()
})
afterEach(cleanup)

describe('Load More', () => {
  it('goes on past a hundred posts to the last one', async () => {
    renderBlog()
    await waitFor(() => expect(shown()).toBe(20))
    for (const expected of [40, 60, 80, 100, 120, TOTAL]) {
      fireEvent.click(screen.getByText(/^Load More/))
      await waitFor(() => expect(shown()).toBe(expected))
    }
    expect(screen.queryByText(/^Load More/)).toBeNull()
  })

  it('that fails keeps the posts on screen and says so', async () => {
    renderBlog()
    await waitFor(() => expect(shown()).toBe(20))
    server.request.mockRejectedValueOnce(new Error('offline'))
    fireEvent.click(screen.getByRole('button', { name: 'Load More (110 remaining)' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('offline'))
    expect(shown()).toBe(20)
  })
})

describe('the status', () => {
  it('starts that status at its first page', async () => {
    renderBlog()
    await waitFor(() => expect(shown()).toBe(20))
    fireEvent.click(screen.getByRole('button', { name: 'Draft' }))
    await waitFor(() => expect(shown()).toBe(1))
    expect(server.request).toHaveBeenLastCalledWith('/api/blog/posts?page=1&per_page=20&status=draft')
  })
})

describe.each(['classic', 'studio'] as const)('a list that cannot be read, in the %s style', (variant) => {
  it('says so, not that there are no posts, and Try again reads it', async () => {
    server.request.mockRejectedValueOnce(new Error('offline'))
    renderBlog(variant)
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not load blog posts')
    expect(screen.queryByText('No blog posts yet')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(shown()).toBe(20))
  })
})

it('a post that moved to the next page between two reads is listed once', () => {
  const page = (ids: number[]) => ({ posts: ids.map(blogPost), total: 3, page: 1, per_page: 2, total_pages: 2 }) as any
  expect(postsOfPages([page([1, 2]), page([2, 3])]).map((post) => post.id)).toEqual(['post-1', 'post-2', 'post-3'])
})
