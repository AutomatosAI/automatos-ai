/**
 * The blog editor against a server that holds one post: what is typed stays when the post is read
 * again, an emptied field is saved as empty, and the address shown is the one the server makes.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const server = vi.hoisted(() => ({ post: null as any, request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: server, default: server }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isAdmin: true }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ canEdit: true }) }))
vi.mock('@/components/shared/markdown-view', () => ({ MarkdownView: () => null }))

import { BlogEditor } from '../blog-editor'
import { EMPTY_BLOG_POST_FORM, keepEdits, postDataFromForm } from '../blog-post-form'

const POST_PATH = '/api/blog/posts/post-1'
const CONTENT = 'Write your post in markdown...'
const EXCERPT = 'Short summary'
const CATEGORY = 'e.g. Research'

function startingPost() {
  return {
    id: 'post-1', workspace_id: 'w1', author_agent_id: null, author_name: 'Harbour Roasters', title: 'Harbour blend',
    slug: 'harbour-blend-2', excerpt: 'Roasted on Thursday.', content: 'Rested for a week.', cover_image_url: 'https://cdn.test/cover.png',
    tags: ['coffee'], category: 'Roasting', status: 'draft', published_at: null, scheduled_for: null, seo_title: 'Blend',
    seo_description: 'A blend.', reading_time_minutes: 1, view_count: 0, created_at: '2026-10-19T08:00:00+00:00',
    updated_at: '2026-10-19T08:00:00+00:00', ai_generated: false, reviewed_at: null,
  }
}

/** The blog routes the editor calls, as api/blog.py answers them. */
async function answer(path: string, options?: { method?: string; body?: string }) {
  if (path === POST_PATH && options?.method === 'PUT') server.post = { ...server.post, ...JSON.parse(options.body ?? '{}') }
  else if (path === `${POST_PATH}/unpublish`) server.post = { ...server.post, status: 'draft' }
  else if (path !== POST_PATH) throw new Error(`unexpected request ${path}`)
  return server.post
}

const savedBody = () => {
  const call = server.request.mock.calls.find(([, options]) => options?.method === 'PUT')
  return call ? JSON.parse(call[1].body) : null
}
const field = (placeholder: string) => screen.getByPlaceholderText(placeholder)
const type = (placeholder: string, value: string) => fireEvent.change(field(placeholder), { target: { value } })

async function openEditor() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const onClose = vi.fn()
  render(<QueryClientProvider client={client}><BlogEditor postId="post-1" onClose={onClose} /></QueryClientProvider>)
  await waitFor(() => expect(field('Post title')).toHaveValue('Harbour blend'))
  return { client, onClose }
}

beforeEach(() => {
  server.post = startingPost()
  server.request.mockReset()
  server.request.mockImplementation(answer)
})
afterEach(cleanup)

describe('the post read again while it is edited', () => {
  it('keeps what was typed and takes in a field changed elsewhere', async () => {
    const { client } = await openEditor()
    type(CONTENT, 'Rested for two weeks.')
    server.post = { ...server.post, view_count: 7, category: 'Coffee' }
    await act(async () => { await client.invalidateQueries() })
    await waitFor(() => expect(field(CATEGORY)).toHaveValue('Coffee'))
    expect(field(CONTENT)).toHaveValue('Rested for two weeks.')
  })

  it('Unpublish keeps the edits not saved yet', async () => {
    server.post = { ...server.post, status: 'published' }
    await openEditor()
    type(CONTENT, 'Rested for two weeks.')
    server.post = { ...server.post, category: 'Coffee' }  // shows when the post has been read again
    fireEvent.click(screen.getByRole('switch'))
    await waitFor(() => expect(field(CATEGORY)).toHaveValue('Coffee'))
    expect(screen.getByText('Draft')).toBeInTheDocument()
    expect(field(CONTENT)).toHaveValue('Rested for two weeks.')
  })

  it('a value typed back to the one before follows the server again', () => {
    const before = { ...EMPTY_BLOG_POST_FORM, title: 'Harbour blend', excerpt: 'Old' }
    const now = { ...before, excerpt: 'New', category: 'Coffee' }
    expect(keepEdits({ ...before, title: 'Mine' }, before, now)).toEqual({ ...now, title: 'Mine' })
    expect(keepEdits(before, before, now)).toEqual(now)
  })
})

describe('a field typed with other spacing than the server gives back', () => {
  const typed = { ...EMPTY_BLOG_POST_FORM, title: 'Harbour blend ', tagsInput: 'coffee,espresso' }
  const saved = { ...EMPTY_BLOG_POST_FORM, title: 'Harbour blend', tagsInput: 'coffee, espresso' }

  it('stays as typed while the server says the same', () => {
    expect(keepEdits(typed, { ...saved, tagsInput: 'coffee' }, saved)).toEqual(typed)
    expect(keepEdits(typed, saved, saved)).toEqual(typed)
  })

  it('follows a change made elsewhere, because it was saved', () => {
    const now = { ...saved, title: 'Harbour espresso', tagsInput: 'decaf' }
    expect(keepEdits(typed, saved, now)).toEqual(now)
  })
})

describe('Save', () => {
  it('sends an emptied field as null, so the server clears it', async () => {
    const { onClose } = await openEditor()
    for (const placeholder of [EXCERPT, CATEGORY, 'https://... or upload your own →', 'Override title for search engines', 'Meta description for search engines']) {
      type(placeholder, '')
    }
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(savedBody()).toEqual({
      title: 'Harbour blend', content: 'Rested for a week.', tags: ['coffee'],
      excerpt: null, cover_image_url: null, category: null, seo_title: null, seo_description: null,
    })
  })

  it('is not there until the post is read', () => {
    server.request.mockImplementation(() => new Promise(() => {}))
    render(<QueryClientProvider client={new QueryClient()}><BlogEditor postId="post-1" onClose={vi.fn()} /></QueryClientProvider>)
    expect(screen.getByRole('status')).toHaveTextContent('Loading post…')
    expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
  })

  it('is not there when the post could not be read, and the reason is', async () => {
    const reason = "The post's text could not be read just now. Try again later."
    server.request.mockRejectedValue(new Error(reason))
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}><BlogEditor postId="post-1" onClose={vi.fn()} /></QueryClientProvider>)
    expect(await screen.findByRole('alert')).toHaveTextContent(reason)
    expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
    expect(screen.queryByPlaceholderText('Post title')).toBeNull()
  })

  it('a new post leaves its empty fields out', () => {
    const data = postDataFromForm({ ...EMPTY_BLOG_POST_FORM, title: 'Harbour blend', content: 'Rested.' })
    expect(JSON.parse(JSON.stringify(data))).toEqual({ title: 'Harbour blend', content: 'Rested.', tags: [] })
  })
})

describe('the address', () => {
  const askToPublish = () => {
    fireEvent.click(screen.getByRole('switch'))
    return within(screen.getByRole('alertdialog'))
  }

  it('is shown, not typed, and Publish names it', async () => {
    await openEditor()
    expect(screen.getByText('harbour-blend-2')).toBeInTheDocument()
    expect(screen.queryByPlaceholderText('my-blog-post-url')).toBeNull()
    expect(askToPublish().getByText('/blog/harbour-blend-2')).toBeInTheDocument()
  })

  it('is not promised when a new title will change it', async () => {
    await openEditor()
    type('Post title', 'Harbour espresso')
    const question = askToPublish()
    expect(question.queryByText(/\/blog\//)).toBeNull()
    expect(question.getByText(/an address made from its new title/)).toBeInTheDocument()
  })
})
