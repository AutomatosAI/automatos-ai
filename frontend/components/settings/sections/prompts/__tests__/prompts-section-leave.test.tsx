/**
 * PRD-293 §4.5, PRD-294 §4.8 — leaving an open prompt with unsaved text asks first, whichever way the person
 * leaves it, also when the move only changes the query (`/settings/prompts?prompt=<slug>` to the list):
 * - the "Prompts" row in the section list, or any link to the list or to another prompt, asks;
 * - the browser's Back to the list asks, and puts the prompt's address back;
 * - a move that keeps the prompt open (one of its runs) never asks, and nothing asks with nothing unsaved.
 */
import type { MouseEvent, ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  listPrompts: vi.fn(), listCategories: vi.fn(), getPrompt: vi.fn(), listVersions: vi.fn(), listChanges: vi.fn(),
  saveDraft: vi.fn(), makeLive: vi.fn(), rollBack: vi.fn(), resetToDefault: vi.fn(), deleteDraft: vi.fn(),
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

import { SECTION_LEAVE_DIALOG_TEST_ID } from '@/components/settings/parts/section-frame'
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
