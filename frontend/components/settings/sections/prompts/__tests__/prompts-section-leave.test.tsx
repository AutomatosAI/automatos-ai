/**
 * PRD-293 §4.5, PRD-294 §4.8 — leaving an open prompt with unsaved text asks first, whichever way the person
 * leaves it, also when the move only changes the query (`/settings/prompts?prompt=<slug>` to the list):
 * - the "Prompts" row in the section list, or any link to the list or to another prompt, asks;
 * - the browser's Back to the list asks, and puts the prompt's address back;
 * - the prompt's own link back to the list is a plain link: the page's one question asks, once, and its Save, Discard,
 *   Stay and a refused Save each do what they say;
 * - a move that keeps the prompt open (one of its runs) never asks, and nothing asks with nothing unsaved.
 */
import type { MouseEvent, ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  listPrompts: vi.fn(), listCategories: vi.fn(), getPrompt: vi.fn(), listVersions: vi.fn(), listChanges: vi.fn(),
  saveDraft: vi.fn(), makeLive: vi.fn(), rollBack: vi.fn(), resetToDefault: vi.fn(), deleteDraft: vi.fn(),
  clearHarnessNote: vi.fn(),
  compareVersions: vi.fn(), listTestCases: vi.fn(), addTestCase: vi.fn(), editTestCase: vi.fn(), deleteTestCase: vi.fn(),
  estimateTestRun: vi.fn(), startTestRun: vi.fn(), listTestRuns: vi.fn(), getTestRun: vi.fn(),
}))
const nav = vi.hoisted(() => ({ search: '', replace: vi.fn(), push: vi.fn() }))

vi.mock('@/lib/api/system-prompts', () => ({ ...api, REASON_MAX_CHARS: 200 }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: nav.replace }),
  usePathname: () => '/settings/prompts',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => {
    const click = (event: MouseEvent<HTMLAnchorElement>) => {
      if (event.defaultPrevented) return
      event.preventDefault()
      nav.push(href)
    }
    return <a href={href} onClick={click} {...rest}>{children}</a>
  },
}))

import Link from 'next/link'

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { PromptsSection, openPromptOf } from '../prompts-section'
import { CASE, CHANGES, IDENTITY, ROUTER, RUN_DONE, versionsWith } from './prompts-fixtures'

const OPEN = '/settings/prompts?prompt=auto-identity'

function serve() {
  api.listPrompts.mockResolvedValue([IDENTITY, ROUTER])
  api.listCategories.mockResolvedValue([])
  api.listVersions.mockResolvedValue(versionsWith(RUN_DONE))
  api.listChanges.mockResolvedValue(CHANGES)
  api.listTestCases.mockResolvedValue([CASE])
  api.listTestRuns.mockResolvedValue([RUN_DONE])
}

/** The section with a prompt open, as the address has it, and links standing in for the section list. */
async function openIdentity() {
  nav.search = 'prompt=auto-identity'
  window.history.replaceState(null, '', OPEN)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <PromptsSection isOperator readOnly={false} />
      <nav data-testid="stand-in-list">
        <Link href="/settings/prompts">Prompts</Link>
        <Link href="/settings/prompts?prompt=routing-classifier">Routing classifier</Link>
        <Link href={`${OPEN}&run=r1`}>Latest run</Link>
      </nav>
    </QueryClientProvider>,
  )
  await screen.findByTestId('prompt-actions')
}

function typeText() {
  fireEvent.change(screen.getByLabelText('Text'), { target: { value: 'Changed.' } })
}

const standIn = (name: string) => within(screen.getByTestId('stand-in-list')).getByText(name)
const listLink = () => standIn('Prompts')
const backLink = () => screen.getByTestId('prompt-back-link')

function refusal(message: string, status: number): Error {
  return Object.assign(new Error(message), { status })
}

/** Clicks the prompt's link back to the list with the text unsaved; the one question it raises. */
function backWithUnsavedText() {
  typeText()
  fireEvent.click(backLink())
  return within(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID))
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  nav.push.mockReset()
  nav.replace.mockReset()
  serve()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  window.history.replaceState(null, '', '/')
})

describe('the open prompt is what the address names', () => {
  it('is the prompt slug, and nothing for the list', () => {
    expect(openPromptOf(new URL(`https://app.example.test${OPEN}&run=r1`))).toBe('auto-identity')
    expect(openPromptOf(new URL('https://app.example.test/settings/prompts'))).toBe('')
  })
})

describe('leaving an open prompt with unsaved text', () => {
  it('asks when the person clicks "Prompts" in the section list, and goes nowhere past the question', async () => {
    await openIdentity()
    typeText()
    fireEvent.click(listLink())

    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Prompts has unsaved changes on Text. Save them before you leave?')).toBeInTheDocument()
    expect(nav.push).not.toHaveBeenCalled()
    expect(screen.getByLabelText('Text')).toHaveValue('Changed.')
  })

  it('asks for a link to another prompt too', async () => {
    await openIdentity()
    typeText()
    fireEvent.click(standIn('Routing classifier'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('Discard puts the text back, then goes to the list', async () => {
    await openIdentity()
    typeText()
    fireEvent.click(listLink())
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Discard' })) })
    expect(nav.push).toHaveBeenCalledWith('/settings/prompts')
  })

  it('asks on the browser’s Back to the list, and puts the prompt’s address back', async () => {
    await openIdentity()
    typeText()
    window.history.replaceState(null, '', '/settings/prompts')
    act(() => { window.dispatchEvent(new PopStateEvent('popstate')) })

    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(`${window.location.pathname}${window.location.search}`).toBe(OPEN)
  })

  it('does not ask for one of the prompt’s own runs, which keeps the text', async () => {
    await openIdentity()
    typeText()
    fireEvent.click(standIn('Latest run'))
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
    expect(nav.push).toHaveBeenCalledWith(`${OPEN}&run=r1`)
  })

  it('does not ask with nothing unsaved', async () => {
    await openIdentity()
    fireEvent.click(listLink())
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
    expect(nav.push).toHaveBeenCalledWith('/settings/prompts')
  })
})

describe('the prompt’s link back to the list', () => {
  it('is a plain link to the list, and goes there at once with nothing unsaved', async () => {
    await openIdentity()
    expect(backLink()).toHaveAttribute('href', '/settings/prompts')
    fireEvent.click(backLink())
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
    expect(nav.push).toHaveBeenCalledWith('/settings/prompts')
  })

  it('with unsaved text, the page’s one question asks, once, and nothing moves past it', async () => {
    await openIdentity()
    const question = backWithUnsavedText()

    expect(question.getByText('Prompts has unsaved changes on Text. Save them before you leave?')).toBeInTheDocument()
    expect(screen.getAllByRole('alertdialog')).toHaveLength(1)
    expect(screen.queryByTestId('prompt-back-dialog')).toBeNull()
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('Save saves the text as a draft, then goes to the list', async () => {
    api.saveDraft.mockResolvedValue(versionsWith(null)[0])
    await openIdentity()
    const question = backWithUnsavedText()
    await act(async () => { fireEvent.click(question.getByRole('button', { name: 'Save' })) })

    expect(api.saveDraft).toHaveBeenCalledWith('p1', 'Changed.', null)
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/settings/prompts'))
    expect(nav.push).toHaveBeenCalledTimes(1)
  })

  it('Discard sends nothing, puts the text back and goes to the list', async () => {
    await openIdentity()
    const question = backWithUnsavedText()
    await act(async () => { fireEvent.click(question.getByRole('button', { name: 'Discard' })) })

    expect(api.saveDraft).not.toHaveBeenCalled()
    expect(screen.getByLabelText('Text')).not.toHaveValue('Changed.')
    expect(nav.push).toHaveBeenCalledWith('/settings/prompts')
  })

  it('Stay keeps the text and the prompt, and goes nowhere', async () => {
    await openIdentity()
    const question = backWithUnsavedText()
    fireEvent.click(question.getByRole('button', { name: 'Stay' }))

    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
    expect(screen.getByLabelText('Text')).toHaveValue('Changed.')
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('a refused Save keeps the text and the prompt, says why, and goes nowhere', async () => {
    api.saveDraft.mockRejectedValue(refusal('Name {agent_nme} is not one this prompt takes.', 422))
    await openIdentity()
    const question = backWithUnsavedText()
    await act(async () => { fireEvent.click(question.getByRole('button', { name: 'Save' })) })

    await waitFor(() => expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull())
    expect(api.saveDraft).toHaveBeenCalledTimes(1)
    expect(screen.getByLabelText('Text')).toHaveValue('Changed.')
    expect(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).toHaveTextContent('Name {agent_nme} is not one this prompt takes.')
    expect(nav.push).not.toHaveBeenCalled()
  })
})
