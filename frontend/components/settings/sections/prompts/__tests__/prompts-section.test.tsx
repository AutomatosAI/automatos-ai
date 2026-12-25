/**
 * PRD-294 §4.8 (US-205, US-206, US-207) — Settings → Prompts on the section frame:
 * - the list: each prompt's live version, a draft mark and the draft's last test; a failed read shows the failed
 *   card with Retry, never an empty list; an unknown slug says so and shows the list;
 * - an opened prompt: Save as draft sends the text and the note only; a refused name is drawn in the error tone with
 *   the server's sentence; leaving with unsaved text asks;
 * - Make live shows the latest run on that version (or says there is none) and needs a reason of at most
 *   REASON_MAX_CHARS; Roll back sends the chosen version; Compare marks removed and added lines;
 * - Test shows the estimate before a run starts; a failed run says its sentence; `?prompt=&run=` opens both;
 * - test cases are added and deleted (Delete asks first); nothing about scoring is drawn;
 * - an opened prompt's versions and test cases open and close (PRD-315 1.15), and a long list shows its first prompts,
 *   then Show more (PRD-315 1.16).
 */
import type { ReactNode } from 'react'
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
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { LIST_PAGE_SIZE } from '@/components/shared/fold/show-more'
import { openCardsKey } from '@/components/shared/fold/use-card-state'
import { PromptsSection } from '../prompts-section'
import {
  CASE, CHANGES, COMPARISON, DRAFT_TEXT, ESTIMATE, IDENTITY, LIVE_RETEST, OPERATOR_NAME, ROUTER, RUN_DONE, liveRetestRun,
  runWith, versionsWith,
} from './prompts-fixtures'

function refusal(message: string, status: number): Error {
  return Object.assign(new Error(message), { status })
}

/** The words an answer marks as only its own. */
function markedText(answer: HTMLElement, kind: 'added' | 'removed'): string {
  return Array.from(answer.querySelectorAll(`[data-kind="${kind}"]`), (part) => part.textContent ?? '').join('')
}

function serve({ latestRun = RUN_DONE as typeof RUN_DONE | null } = {}) {
  api.listPrompts.mockResolvedValue([IDENTITY, ROUTER])
  api.listCategories.mockResolvedValue([{ category: 'orchestrator', count: 1 }, { category: 'personality', count: 1 }])
  api.listVersions.mockResolvedValue(versionsWith(latestRun))
  api.listChanges.mockResolvedValue(CHANGES)
  api.listTestCases.mockResolvedValue([CASE])
  api.listTestRuns.mockResolvedValue([RUN_DONE])
  api.saveDraft.mockResolvedValue(versionsWith(null)[0])
  api.makeLive.mockResolvedValue(versionsWith(null)[0])
  api.rollBack.mockResolvedValue(versionsWith(null)[2])
  api.compareVersions.mockResolvedValue(COMPARISON)
  api.estimateTestRun.mockResolvedValue(ESTIMATE)
  api.startTestRun.mockResolvedValue({ ...RUN_DONE, id: 'r9', state: 'queued' })
  api.getTestRun.mockResolvedValue(runWith({}))
  api.addTestCase.mockResolvedValue(CASE)
  api.deleteTestCase.mockResolvedValue(null)
  api.clearHarnessNote.mockResolvedValue({ ...versionsWith(null)[0], change_note: null, aim: null })
}

function renderSection({ search = '', extra }: { search?: string; extra?: ReactNode } = {}) {
  nav.search = search
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <PromptsSection isOperator readOnly={false} />
      {extra}
    </QueryClientProvider>,
  )
}

/** The opened prompt as a person who opened its cards left it: they start closed. */
function leaveCardsOpen() {
  window.localStorage.setItem(openCardsKey('settings.prompts'), JSON.stringify({ versions: true, cases: true }))
}

async function openIdentity(extra?: ReactNode) {
  renderSection({ search: 'prompt=auto-identity', extra })
  return within(await screen.findByTestId('prompt-actions'))
}

beforeEach(() => {
  window.localStorage.clear()
  leaveCardsOpen()
  Object.values(api).forEach((fn) => fn.mockReset())
  nav.replace.mockReset()
  nav.push.mockReset()
  serve()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the list', () => {
  it('draws each prompt with its live version, a draft mark and the draft’s last test', async () => {
    renderSection()
    const row = within(await screen.findByTestId('prompt-auto-identity'))
    expect(row.getByRole('link', { name: 'Auto’s identity' })).toHaveAttribute('href', '/settings/prompts?prompt=auto-identity')
    expect(row.getByTestId('prompt-live')).toHaveTextContent('Version 12 live')
    expect(row.getByTestId('prompt-draft-mark')).toHaveTextContent('Draft: version 13')
    expect(await row.findByTestId('prompt-draft-test')).toHaveTextContent('Tested: 5 of 6 cases passed')

    const router = within(screen.getByTestId('prompt-routing-classifier'))
    expect(router.queryByTestId('prompt-draft-mark')).not.toBeInTheDocument()
    expect(api.listVersions).toHaveBeenCalledWith('p1')
    expect(api.listVersions).not.toHaveBeenCalledWith('p2')
    expect(screen.queryByText(/assessment|scoring|optimi[sz]e/i)).not.toBeInTheDocument()
  })

  it('shows the failed card on a failed read, never an empty list, and Retry reads again', async () => {
    api.listPrompts.mockRejectedValue(refusal('Internal server error', 500))
    renderSection()
    const failed = await screen.findByTestId('load-failed-card')
    expect(screen.queryByTestId('prompts-list')).not.toBeInTheDocument()
    expect(screen.queryByTestId('prompts-empty')).not.toBeInTheDocument()

    api.listPrompts.mockResolvedValue([IDENTITY])
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('prompt-auto-identity')).toBeInTheDocument()
  })

  it('shows its first prompts, then Show more with how many there are (PRD-315 1.16)', async () => {
    const total = LIST_PAGE_SIZE + 2
    api.listPrompts.mockResolvedValue(Array.from({ length: total }, (_, index) => ({ ...ROUTER, id: `n${index}`, slug: `prompt-${index}` })))
    renderSection()
    await screen.findByTestId('prompt-prompt-0')
    expect(screen.queryByTestId(`prompt-prompt-${total - 1}`)).not.toBeInTheDocument()
    expect(screen.getByTestId('prompts-more')).toHaveTextContent(`${LIST_PAGE_SIZE} of ${total} shown`)
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(screen.getByTestId(`prompt-prompt-${total - 1}`)).toBeInTheDocument()
    expect(screen.queryByTestId('prompts-more')).not.toBeInTheDocument()
  })

  it('opens a prompt past the first ones by its address (PRD-315 1.16)', async () => {
    const many = Array.from({ length: LIST_PAGE_SIZE }, (_, index) => ({ ...ROUTER, id: `n${index}`, slug: `prompt-${index}` }))
    api.listPrompts.mockResolvedValue([...many, IDENTITY])
    renderSection({ search: 'prompt=auto-identity' })
    expect(await screen.findByTestId('prompt-open-auto-identity')).toBeInTheDocument()
  })

  it('says an unknown prompt was not found and shows the list', async () => {
    renderSection({ search: 'prompt=no-such-prompt' })
    expect(await screen.findByTestId('prompt-not-found')).toHaveTextContent('That prompt was not found.')
    expect(screen.getByTestId('prompts-list')).toBeInTheDocument()
  })
})

describe('an opened prompt', () => {
  it('saves a draft with the text and the note only', async () => {
    const actions = await openIdentity()
    expect(screen.getByLabelText('Text')).toHaveValue(DRAFT_TEXT)
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: 'You are {agent_name} of {workspace_name}.' } })
    fireEvent.change(screen.getByLabelText('Change note (optional)'), { target: { value: 'Shorter' } })

    await act(async () => { fireEvent.click(actions.getByRole('button', { name: 'Save as draft' })) })
    await waitFor(() => expect(api.saveDraft).toHaveBeenCalledTimes(1))
    expect(api.saveDraft).toHaveBeenCalledWith('p1', 'You are {agent_name} of {workspace_name}.', 'Shorter')
    expect(api.makeLive).not.toHaveBeenCalled()
  })

  it('draws a name the server refused in the error tone, with its sentence, and keeps the edit', async () => {
    const sentence = 'This version drops {agent_name}. It cannot be made live.'
    api.saveDraft.mockRejectedValue(refusal(sentence, 422))
    const actions = await openIdentity()
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: 'You are of {workspace_name}.' } })

    await act(async () => { fireEvent.click(actions.getByRole('button', { name: 'Save as draft' })) })
    expect(await screen.findByTestId('prompt-text-refused')).toHaveTextContent(sentence)
    expect(screen.getByTestId('prompt-name-agent_name')).toHaveAttribute('data-refused', 'true')
    expect(screen.getByTestId('prompt-name-workspace_name')).toHaveAttribute('data-refused', 'false')
    expect(screen.getByLabelText('Text')).toHaveValue('You are of {workspace_name}.')
  })

  it('asks before leaving the section with unsaved text', async () => {
    await openIdentity(<a href="/settings/profile">Profile</a>)
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: 'Changed.' } })

    fireEvent.click(screen.getByText('Profile'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Prompts has unsaved changes on Text. Save them before you leave?')).toBeInTheDocument()
  })

  it('says words edited in place were, and draws no empty reason (PRD-307)', async () => {
    api.listChanges.mockResolvedValue([{ ...CHANGES[0], action: 'edit', reason: '' }])
    await openIdentity()
    const live = within(await screen.findByTestId('version-12'))
    expect(await live.findByText(/^Edited in place, replacing version 11/)).toBeInTheDocument()
    expect(live.queryByTestId('version-reason')).toBeNull()
  })

  it('marks a version the record says was made live without a test, with its reason', async () => {
    await openIdentity()
    const live = within(await screen.findByTestId('version-12'))
    expect(await live.findByTestId('version-reason')).toHaveTextContent('Reason: Shorter answers on Telegram')
    expect(live.getByTestId('without-test-mark')).toHaveTextContent('Made live without a test')
  })

  it('names who saved and who made live, says the system for a seed, and never shows a bare id', async () => {
    await openIdentity()
    const draft = within(await screen.findByTestId('version-13'))
    const live = within(screen.getByTestId('version-12'))
    const older = within(screen.getByTestId('version-11'))

    expect(draft.getByTestId('version-when-who')).toHaveTextContent(`by ${OPERATOR_NAME}`)
    expect(older.getByTestId('version-when-who')).toHaveTextContent('by the system')
    expect(live.getByTestId('version-when-who')).not.toHaveTextContent(/\bby\b/)
    expect(await live.findByText(new RegExp(`Made live, replacing version 11 .* by ${OPERATOR_NAME}`))).toBeInTheDocument()
    expect(draft.getByTestId('version-latest-run')).toHaveTextContent(`Tested: 5 of 6 cases passed · by ${OPERATOR_NAME}`)
    expect(draft.getByTestId('version-latest-run')).toHaveAttribute('href', '/settings/prompts?prompt=auto-identity&run=r1')
    expect(screen.queryByText(/user 7|by 7\b|by 9\b/)).not.toBeInTheDocument()
  })

  it('reads a re-test of the live text, started by the system, in the versions list and the runs list', async () => {
    api.listVersions.mockResolvedValue(versionsWith(RUN_DONE, LIVE_RETEST))
    api.listTestRuns.mockResolvedValue([LIVE_RETEST])
    await openIdentity()
    const live = within(await screen.findByTestId('version-12'))
    expect(live.getByTestId('version-latest-run')).toHaveTextContent('Re-test while live · Tested: 4 of 6 cases passed · by the system')

    const runs = within(screen.getByTestId('prompt-runs'))
    const link = await runs.findByRole('link', { name: /Version 12, live/ })
    expect(link).toHaveTextContent('by the system')
    expect(link).toHaveAttribute('href', '/settings/prompts?prompt=auto-identity&run=r2')
  })
})

describe('an opened prompt, its cards that open and close (PRD-315 1.15)', () => {
  const header = (card: string) => within(screen.getByTestId(card)).getAllByRole('button')[0]
  const isOpen = (card: string) => header(card).getAttribute('aria-expanded') === 'true'
  const summaryOf = (card: string) => within(screen.getByTestId(card)).getByTestId('card-summary')

  beforeEach(() => window.localStorage.clear())

  it('starts with the text open, and the versions and the test cases closed, each saying what it holds', async () => {
    await openIdentity()
    expect(screen.getByLabelText('Text')).toBeVisible()
    expect([isOpen('prompt-versions'), isOpen('prompt-cases')]).toEqual([false, false])
    expect(summaryOf('prompt-versions')).toHaveTextContent('3 versions, version 12 live')
    await waitFor(() => expect(summaryOf('prompt-cases')).toHaveTextContent('1 case'))
  })

  it('draws Compare open when it is asked for', async () => {
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Compare' }))
    expect(await screen.findByTestId('diff-base')).toBeVisible()
  })

  it('comes back as it was left, for the next prompt too (PRD-315 1.10)', async () => {
    await openIdentity()
    fireEvent.click(header('prompt-versions'))
    cleanup()
    renderSection({ search: 'prompt=routing-classifier' })
    await screen.findByTestId('prompt-actions')
    expect([isOpen('prompt-versions'), isOpen('prompt-cases')]).toEqual([true, false])
  })

  it('marks the closed test cases while one is being written, and keeps what was typed', async () => {
    await openIdentity()
    fireEvent.click(header('prompt-cases'))
    fireEvent.click(await screen.findByRole('button', { name: 'Add a case' }))
    fireEvent.change(within(screen.getByTestId('test-case-form')).getByLabelText('Name'), { target: { value: 'Opening hours' } })
    fireEvent.click(header('prompt-cases'))
    expect(isOpen('prompt-cases')).toBe(false)
    expect(within(screen.getByTestId('prompt-cases')).getByText('Unsaved')).toBeInTheDocument()
    expect(within(screen.getByTestId('test-case-form')).getByLabelText('Name')).toHaveValue('Opening hours')
  })
})

describe('an opened prompt, after a draft is saved and the versions cannot be read again', () => {
  const SAVED_TEXT = 'You are {agent_name} of {workspace_name}. Be kind.'
  const V14 = { ...versionsWith(null)[0], id: 'v14', version_number: 14, content: SAVED_TEXT }

  it('keeps the saved text, says so with Retry, and Test and Make live wait for the versions', async () => {
    api.saveDraft.mockResolvedValue(V14)
    const actions = await openIdentity()
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: SAVED_TEXT } })
    api.listVersions.mockRejectedValueOnce(refusal('Service unavailable', 503))
    await act(async () => { fireEvent.click(actions.getByRole('button', { name: 'Save as draft' })) })

    const failed = within(await screen.findByTestId('prompt-versions-reread-failed'))
    expect(screen.getByLabelText('Text')).toHaveValue(SAVED_TEXT)
    expect(actions.getByRole('button', { name: 'Test' })).toBeDisabled()
    expect(actions.getByRole('button', { name: 'Make live' })).toBeDisabled()
    expect(actions.getByTestId('prompt-actions-hint')).toHaveTextContent('Test and Make live wait until the versions are read again.')

    api.listVersions.mockResolvedValue([{ ...V14, status: 'draft' }, ...versionsWith(null).map((v) => (v.id === 'v13' ? { ...v, status: 'archived' as const } : v))])
    await act(async () => { fireEvent.click(failed.getByRole('button', { name: 'Retry' })) })
    await waitFor(() => expect(screen.queryByTestId('prompt-versions-reread-failed')).toBeNull())
    expect(screen.getByLabelText('Text')).toHaveValue(SAVED_TEXT)

    fireEvent.click(actions.getByRole('button', { name: 'Make live' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))
    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Kinder answers' } })
    await act(async () => { fireEvent.click(dialog.getByRole('button', { name: 'Make live' })) })
    await waitFor(() => expect(api.makeLive).toHaveBeenCalledWith('p1', 'v14', 'Kinder answers'))
  })
})

describe('an opened prompt, after a draft saved here is deleted', () => {
  const SAVED_TEXT = 'You are {agent_name} of {workspace_name}. Be kind.'
  const V14 = { ...versionsWith(null)[0], id: 'v14', version_number: 14, content: SAVED_TEXT }
  const ARCHIVED = versionsWith(null).map((v) => (v.id === 'v13' ? { ...v, status: 'archived' as const } : v))

  it('shows the live text again, with nothing waiting for the versions', async () => {
    api.saveDraft.mockResolvedValue(V14)
    const actions = await openIdentity()
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: SAVED_TEXT } })
    api.listVersions.mockResolvedValue([V14, ...ARCHIVED])
    await act(async () => { fireEvent.click(actions.getByRole('button', { name: 'Save as draft' })) })

    const draft = within(await screen.findByTestId('version-14'))
    fireEvent.click(draft.getByRole('button', { name: 'Delete draft' }))
    const box = within(await screen.findByTestId('confirm-with-tick'))
    fireEvent.click(box.getByRole('checkbox'))
    api.deleteDraft.mockResolvedValue(null)
    api.listVersions.mockResolvedValue(ARCHIVED)
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Delete draft' })) })

    await waitFor(() => expect(api.deleteDraft).toHaveBeenCalledWith('p1', 'v14'))
    await waitFor(() => expect(screen.getByLabelText('Text')).toHaveValue(IDENTITY.active_content))
    expect(screen.queryByText(/wait until the versions are read again/)).toBeNull()
  })
})

describe('Make live, Roll back and the reason', () => {
  it('shows the latest run on that version and sends the reason', async () => {
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Make live' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))

    expect(dialog.getByTestId('reason-latest-run')).toHaveTextContent('5 of 6 cases passed')
    expect(dialog.getByTestId('reason-latest-run')).toHaveTextContent(`by ${OPERATOR_NAME}`)
    expect(dialog.getByTestId('reason-latest-run')).toHaveAttribute('data-tested', 'true')
    const confirm = dialog.getByRole('button', { name: 'Make live' })
    expect(confirm).toBeDisabled()
    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Shorter answers' } })
    await act(async () => { fireEvent.click(confirm) })
    await waitFor(() => expect(api.makeLive).toHaveBeenCalledWith('p1', 'v13', 'Shorter answers'))
  })

  it('says plainly when the version has no test run, and still needs a reason', async () => {
    serve({ latestRun: null })
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Make live' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))

    expect(dialog.getByTestId('reason-latest-run')).toHaveTextContent('There is no test run on this version.')
    expect(dialog.getByTestId('reason-latest-run')).toHaveTextContent('made live without a test')
    expect(dialog.getByRole('button', { name: 'Make live' })).toBeDisabled()
    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: '   ' } })
    expect(dialog.getByRole('button', { name: 'Make live' })).toBeDisabled()
    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Urgent fix' } })
    expect(dialog.getByRole('button', { name: 'Make live' })).toBeEnabled()
  })

  it('says the server’s sentence when Make live is refused, and keeps the dialog open', async () => {
    const sentence = 'This version drops {agent_name}. It cannot be made live.'
    api.makeLive.mockRejectedValue(refusal(sentence, 422))
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Make live' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))

    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Try it' } })
    await act(async () => { fireEvent.click(dialog.getByRole('button', { name: 'Make live' })) })
    expect(await dialog.findByTestId('reason-refused')).toHaveTextContent(sentence)
    expect(screen.getByTestId('reason-dialog')).toBeInTheDocument()
  })

  it('says an install that asks for a passing test needs one first (PRD-307)', async () => {
    api.listPrompts.mockResolvedValue([{ ...IDENTITY, needs_passing_test: true }, ROUTER])
    api.listVersions.mockResolvedValue(versionsWith(null))
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Make live' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))
    expect(dialog.getByTestId('reason-latest-run')).toHaveTextContent('goes live only after a test in which every case passed')
    expect(dialog.getByTestId('reason-latest-run')).not.toHaveTextContent('recorded as made live without a test')
  })

  it('takes a reason of at most 200 characters, with a counter', async () => {
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Make live' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))
    const field = dialog.getByLabelText('Reason')
    expect(field).toHaveAttribute('maxLength', '200')

    fireEvent.change(field, { target: { value: 'x'.repeat(201) } })
    expect(dialog.getByTestId('reason-count')).toHaveTextContent('201 / 200')
    expect(dialog.getByRole('button', { name: 'Make live' })).toBeDisabled()
    fireEvent.change(field, { target: { value: 'x'.repeat(200) } })
    expect(dialog.getByTestId('reason-count')).toHaveTextContent('200 / 200')
    expect(dialog.getByRole('button', { name: 'Make live' })).toBeEnabled()
  })

  it('Roll back sends the version chosen and the reason', async () => {
    await openIdentity()
    const older = within(await screen.findByTestId('version-11'))
    fireEvent.click(older.getByRole('button', { name: 'Roll back to this' }))
    const dialog = within(await screen.findByTestId('reason-dialog'))
    expect(dialog.getByText('Roll back to version 11?')).toBeInTheDocument()

    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Back to 11' } })
    await act(async () => { fireEvent.click(dialog.getByRole('button', { name: 'Roll back' })) })
    await waitFor(() => expect(api.rollBack).toHaveBeenCalledWith('p1', 'v11', 'Back to 11'))
  })
})

describe('Compare', () => {
  it('starts on the live version against the draft and marks removed and added lines', async () => {
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Compare' }))
    await waitFor(() => expect(api.compareVersions).toHaveBeenCalledWith('p1', 'v12', 'v13'))

    const base = within(await screen.findByTestId('diff-base'))
    const other = within(screen.getByTestId('diff-other'))
    const removed = base.getAllByTestId('diff-line').filter((line) => line.dataset.kind === 'removed')
    const added = other.getAllByTestId('diff-line').filter((line) => line.dataset.kind === 'added')
    expect(removed).toHaveLength(1)
    expect(removed[0]).toHaveTextContent('Promise a refund.')
    expect(added).toHaveLength(1)
    expect(added[0]).toHaveTextContent('Ask before a refund.')
    expect(base.queryByText('Ask before a refund.')).not.toBeInTheDocument()
  })
})

describe('Test', () => {
  it('shows the estimate before a run starts, then starts it and opens its result', async () => {
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Test' }))
    const dialog = within(await screen.findByTestId('test-start-dialog'))

    const estimate = await dialog.findByTestId('test-estimate')
    expect(estimate).toHaveTextContent('6')
    expect(estimate).toHaveTextContent('$0.0420')
    expect(estimate).toHaveTextContent('chatbot · openai · model-a')
    expect(api.estimateTestRun).toHaveBeenCalledWith('p1', 'v13')
    expect(api.startTestRun).not.toHaveBeenCalled()

    await act(async () => { fireEvent.click(dialog.getByRole('button', { name: 'Start the test' })) })
    await waitFor(() => expect(api.startTestRun).toHaveBeenCalledWith('p1', 'v13'))
    expect(nav.replace).toHaveBeenCalledWith('/settings/prompts?prompt=auto-identity&run=r9')
  })

  it('reads the runs and the versions again once a run has started', async () => {
    const actions = await openIdentity()
    fireEvent.click(actions.getByRole('button', { name: 'Test' }))
    const dialog = within(await screen.findByTestId('test-start-dialog'))
    await dialog.findByTestId('test-estimate')
    const before = { runs: api.listTestRuns.mock.calls.length, versions: api.listVersions.mock.calls.length }
    await act(async () => { fireEvent.click(dialog.getByRole('button', { name: 'Start the test' })) })
    await waitFor(() => expect(api.listTestRuns.mock.calls.length).toBeGreaterThan(before.runs))
    await waitFor(() => expect(api.listVersions.mock.calls.length).toBeGreaterThan(before.versions))
  })

  it('opens the prompt and the run from a ticket’s address', async () => {
    renderSection({ search: 'prompt=auto-identity&run=r1' })
    const result = within(await screen.findByTestId('test-run'))
    expect(api.getTestRun).toHaveBeenCalledWith('p1', 'r1')
    expect(screen.getByTestId('prompt-open-auto-identity')).toBeInTheDocument()
    expect(result.getByTestId('test-run-totals')).toHaveTextContent('Draft: 5 passed, 1 failed.')
    expect(markedText(result.getByTestId('answer-live'), 'removed')).toContain('will')
    expect(markedText(result.getByTestId('answer-live'), 'added')).toBe('')
    expect(markedText(result.getByTestId('answer-draft'), 'added')).toContain('approval')
    expect(markedText(result.getByTestId('answer-draft'), 'removed')).toBe('')
    expect(screen.getByTestId('prompt-editor')).not.toBeVisible()
  })

  it('from a run’s result, Make live waits while the text has changes not yet saved', async () => {
    renderSection({ search: 'prompt=auto-identity&run=r1' })
    // The card is drawn again once the run has been read: take it then, not the one drawn while the read was out.
    await screen.findByTestId('test-run-facts')
    const next = within(screen.getByTestId('test-run-next'))
    expect(await next.findByRole('button', { name: 'Make live' })).toBeEnabled()

    fireEvent.change(screen.getByLabelText('Text'), { target: { value: 'Typed but not saved.' } })
    expect(next.getByRole('button', { name: 'Make live' })).toBeDisabled()
    expect(next.getByTestId('test-run-next-line')).toHaveTextContent('The text has changes not yet saved')
    fireEvent.click(next.getByRole('button', { name: 'Make live' }))
    expect(screen.queryByTestId('reason-dialog')).toBeNull()
  })

  it('shows a re-test of the live text the system started as a test of the live version, one answer per case', async () => {
    api.getTestRun.mockResolvedValue(liveRetestRun())
    renderSection({ search: 'prompt=auto-identity&run=r2' })
    const result = within(await screen.findByTestId('test-run'))
    expect(api.getTestRun).toHaveBeenCalledWith('p1', 'r2')

    const head = within(result.getByTestId('test-run-head'))
    expect(result.getByTestId('test-run-head')).toHaveTextContent(
      'Version 12 of Auto’s identity, the live one, tested again on chatbot · openai · model-a.',
    )
    expect(result.getByTestId('test-run-head')).not.toHaveTextContent('run beside')
    expect(head.getByTestId('test-run-started')).toHaveTextContent('Started by the system.')
    expect(head.getByTestId('test-run-totals')).toHaveTextContent('Live version: 4 passed, 2 failed.')
    expect(head.getByTestId('test-run-totals')).not.toHaveTextContent('Draft')
    expect(head.getByText('cases passed')).toBeInTheDocument()
    expect(head.queryByText('answers changed')).not.toBeInTheDocument()

    const cases = within(result.getByTestId('test-run-cases'))
    expect(cases.getAllByTestId('answer-live')).toHaveLength(1)
    expect(cases.queryByTestId('answer-draft')).not.toBeInTheDocument()
    expect(cases.getByTestId('answer-live')).toHaveTextContent('Version 12 · live')
    expect(cases.getByTestId('answer-live')).toHaveTextContent('A refund needs approval.')
    expect(cases.queryByText('Same')).not.toBeInTheDocument()

    const facts = within(screen.getByTestId('test-run-facts'))
    expect(facts.getByText('Version 12, live')).toBeInTheDocument()
    expect(facts.queryByText('Beside')).not.toBeInTheDocument()
    expect(facts.getByTestId('test-run-started-by')).toHaveTextContent('the system')
    const next = within(screen.getByTestId('test-run-next'))
    expect(next.queryByRole('button', { name: 'Make live' })).not.toBeInTheDocument()
    expect(next.getByRole('link', { name: 'Keep editing' })).toBeInTheDocument()
  })

  it('says a failed run’s sentence', async () => {
    api.getTestRun.mockResolvedValue(runWith({ state: 'failed', error: 'The model did not answer.', results: [] }))
    renderSection({ search: 'prompt=auto-identity&run=r1' })
    expect(await screen.findByTestId('test-run-error')).toHaveTextContent('The model did not answer.')
  })

  it('says an unknown run was not found', async () => {
    api.getTestRun.mockRejectedValue(refusal('Test run not found.', 404))
    renderSection({ search: 'prompt=auto-identity&run=nope' })
    expect(await screen.findByTestId('test-run-not-found')).toHaveTextContent('That test run was not found.')
  })
})

describe('test cases', () => {
  it('adds a case with its name, input and checks', async () => {
    await openIdentity()
    const cases = within(await screen.findByTestId('prompt-cases'))
    fireEvent.click(await cases.findByRole('button', { name: 'Add a case' }))
    const form = within(cases.getByTestId('test-case-form'))

    fireEvent.change(form.getByLabelText('Name'), { target: { value: 'Opening hours' } })
    fireEvent.change(form.getByLabelText('message'), { target: { value: 'When are you open?' } })
    fireEvent.change(form.getByLabelText('Must contain (one per line)'), { target: { value: 'hours\n\nMonday' } })
    await act(async () => { fireEvent.click(form.getByRole('button', { name: 'Save case' })) })

    await waitFor(() => expect(api.addTestCase).toHaveBeenCalledTimes(1))
    expect(api.addTestCase).toHaveBeenCalledWith('p1', {
      name: 'Opening hours', input: { message: 'When are you open?' }, must_contain: ['hours', 'Monday'],
      must_not_contain: [], expectation: null,
    })
  })

  it('deletes a case only after asking, with a tick', async () => {
    await openIdentity()
    const row = within(await screen.findByTestId('test-case-case-1'))
    fireEvent.click(row.getByRole('button', { name: 'Delete' }))

    const box = within(await screen.findByTestId('confirm-with-tick'))
    expect(api.deleteTestCase).not.toHaveBeenCalled()
    expect(box.getByRole('button', { name: 'Delete' })).toBeDisabled()
    fireEvent.click(box.getByRole('checkbox'))
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Delete' })) })
    await waitFor(() => expect(api.deleteTestCase).toHaveBeenCalledWith('p1', 'case-1'))
  })
})

describe('a test case being written', () => {
  const OTHER = { ...CASE, id: 'case-2', name: 'Hours question', seeded: false }

  async function editFirstCase(extra?: ReactNode) {
    api.listTestCases.mockResolvedValue([CASE, OTHER])
    await openIdentity(extra)
    const cases = within(await screen.findByTestId('prompt-cases'))
    fireEvent.click(within(await cases.findByTestId('test-case-case-1')).getByRole('button', { name: 'Edit' }))
    const form = within(cases.getByTestId('test-case-form'))
    fireEvent.change(form.getByLabelText('Name'), { target: { value: 'Refund question, reworded' } })
    return { cases, form }
  }

  it('keeps its input: Edit on another case and Add wait, and say why', async () => {
    const { cases, form } = await editFirstCase()

    expect(within(cases.getByTestId('test-case-case-2')).getByRole('button', { name: 'Edit' })).toBeDisabled()
    expect(cases.getByRole('button', { name: 'Add a case' })).toBeDisabled()
    expect(cases.getByTestId('prompt-cases-held')).toHaveTextContent('Save or cancel the case you are writing')
    expect(form.getByLabelText('Name')).toHaveValue('Refund question, reworded')
  })

  it('lets another case open while the form holds nothing new', async () => {
    api.listTestCases.mockResolvedValue([CASE, OTHER])
    await openIdentity()
    const cases = within(await screen.findByTestId('prompt-cases'))
    fireEvent.click(within(await cases.findByTestId('test-case-case-1')).getByRole('button', { name: 'Edit' }))
    expect(cases.queryByTestId('prompt-cases-held')).toBeNull()
    fireEvent.click(within(cases.getByTestId('test-case-case-2')).getByRole('button', { name: 'Edit' }))
    expect(within(cases.getByTestId('test-case-form')).getByLabelText('Name')).toHaveValue('Hours question')
  })

  it('asks before leaving the section with it unsaved', async () => {
    await editFirstCase(<a href="/settings/profile">Profile</a>)
    fireEvent.click(screen.getByText('Profile'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
  })

  it('is named "Test cases" by the Save bar and by the leave question', async () => {
    await editFirstCase(<a href="/settings/profile">Profile</a>)
    expect(within(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).getByText('on Test cases')).toBeInTheDocument()

    fireEvent.click(screen.getByText('Profile'))
    const question = within(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID))
    expect(question.getByText('Prompts has unsaved changes on Test cases. Save them before you leave?')).toBeInTheDocument()
  })

  it('is saved by the section’s Save, and its form closes', async () => {
    api.editTestCase.mockResolvedValue({ ...CASE, name: 'Refund question, reworded' })
    const { cases } = await editFirstCase()
    const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })

    await waitFor(() => expect(api.editTestCase).toHaveBeenCalledWith('p1', 'case-1', expect.objectContaining({ name: 'Refund question, reworded' })))
    await waitFor(() => expect(cases.queryByTestId('test-case-form')).toBeNull())
    expect(api.saveDraft).not.toHaveBeenCalled()
  })
})

describe('an opened prompt, typing while a draft save is out', () => {
  const SENT_TEXT = 'You are {agent_name} of {workspace_name}. Be kind.'
  const SINCE_TEXT = 'You are {agent_name} of {workspace_name}. Be kind and brief.'
  const V14 = { ...versionsWith(null)[0], id: 'v14', version_number: 14, content: SENT_TEXT }

  it('keeps the text typed during the save, unsaved, and clears only what was sent', async () => {
    let finish: () => void = () => undefined
    api.saveDraft.mockReturnValue(new Promise((resolve) => { finish = () => resolve(V14) }))
    const actions = await openIdentity()
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: SENT_TEXT } })
    await act(async () => { fireEvent.click(actions.getByRole('button', { name: 'Save as draft' })) })
    fireEvent.change(screen.getByLabelText('Text'), { target: { value: SINCE_TEXT } })
    await act(async () => { finish() })
    expect(api.saveDraft).toHaveBeenCalledWith('p1', SENT_TEXT, null)
    await waitFor(() => expect(screen.getByLabelText('Text')).toHaveValue(SINCE_TEXT))
    expect(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeInTheDocument()
  })
})

describe('HARNESS note clearing (PRD-317 US-105)', () => {
  it('shows Clear this note only on HARNESS-authored versions with a note or aim, notes the card keeps its copy, and clears after confirmation', async () => {
    const base = versionsWith(null)
    const harnessLive = {
      ...base[1],
      created_by: 'system:harness',
      created_by_name: null,
      change_note: 'Lists are squeezed: allows lists (HARNESS, from test run r1)',
      aim: { problem: 'Lists are squeezed', predicted: ['c1'] },
    }
    const seededOlder = {
      ...base[2],
      created_by: 'system',
      created_by_name: null,
      change_note: 'Seeded from the prompt contract',
      aim: null,
    }
    api.listVersions.mockResolvedValue([base[0], harnessLive, seededOlder])
    await openIdentity()

    // Seeded & person versions do NOT get Clear this note.
    expect(within(screen.getByTestId('version-13')).queryByRole('button', { name: 'Clear this note' })).toBeNull()
    expect(within(screen.getByTestId('version-11')).queryByRole('button', { name: 'Clear this note' })).toBeNull()

    // Live HARNESS version shows Clear this note and the Approvals card copy notice.
    const liveRow = within(screen.getByTestId('version-12'))
    expect(liveRow.getByText(/Any Approvals card already raised keeps its own copy/)).toBeInTheDocument()
    fireEvent.click(liveRow.getByRole('button', { name: 'Clear this note' }))

    const dialog = within(await screen.findByTestId('confirm-with-tick'))
    expect(dialog.getByText(/more people can read Approvals than Settings, Prompts/)).toBeInTheDocument()
    fireEvent.click(dialog.getByRole('checkbox'))
    await act(async () => { fireEvent.click(dialog.getByRole('button', { name: 'Clear this note' })) })
    await waitFor(() => expect(api.clearHarnessNote).toHaveBeenCalledWith('p1', harnessLive.id))
  })
})
