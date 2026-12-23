/**
 * PRD-307 §4.3 — "Versions and tests" of a workspace's own prompt:
 * - the dialog opens on the prompt's own address (Auto's on the agent the server answers), with its versions, who
 *   changed them, its test cases and runs, and nothing to reset to; a test run opens in place, with no address;
 * - it starts with the words typed on the page behind, and saves them as a draft;
 * - the page behind is told once, on close, which words went live, and not told when none did;
 * - opened again, it reads everything again, since the page behind changes the same words; a draft older than the
 *   words in use says so;
 * - closing with a text not saved asks: Stay keeps it, Discard drops it, Save saves the draft and closes; it says what
 *   becomes of the words typed behind; leaving the browser tab asks too; the keyboard goes back to the button;
 * - a case gives exactly the values the prompt reads; a test says who pays; the install's gate is said before it refuses;
 * - words nobody has changed yet have no version and say so; a reader changes nothing; a failed read says why.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => '/agents/12/persona',
}))
vi.mock('next/dynamic', async () => ({ default: (await import('./prompts-double')).dynamicAsLazy }))

import {
  NEEDS_A_PASSING_TEST, NOTHING_CHANGED_YET, NOT_PASSED, NO_VERSION_YET_LINE, WORDS_IN_USE, liveSince,
} from '@/components/settings/sections/prompts/copy'
import {
  CASE, DRAFT_TEXT, RUN_DONE, versionsWith,
} from '@/components/settings/sections/prompts/__tests__/prompts-fixtures'
import { HELD_LINE, READ_FAILED, REPLACED_BEHIND, TYPED_BEHIND, VERSIONS_AND_TESTS } from '../copy'
import { VersionsAndTests, type VersionsAndTestsProps } from '../versions-and-tests'
// Loaded here, so the first test does not wait for the dialog's modules inside its own time limit.
import '../workspace-prompt-dialog'
import { DRAFT_ID, IN_USE, PERSONA_AT, promptAnswer, sent, servePrompt } from './prompts-double'

const CLOSE_ASKS = 'workspace-prompt-close-dialog'

function show(props: Partial<VersionsAndTestsProps> = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 60_000 } } }) // as the app's
  const onChanged = vi.fn()
  render(
    <QueryClientProvider client={client}>
      <VersionsAndTests kind="agent_persona" target="12" onChanged={onChanged} {...props} />
    </QueryClientProvider>,
  )
  return onChanged
}

async function openIt(props: Partial<VersionsAndTestsProps> = {}) {
  const onChanged = show(props)
  fireEvent.click(screen.getByText(VERSIONS_AND_TESTS))
  const dialog = await screen.findByTestId('workspace-prompt-dialog')
  await within(dialog).findByTestId('prompt-text-card')
  return { onChanged, dialog: within(dialog) }
}

type Dialog = Pick<typeof screen, 'getByText' | 'getByLabelText'>

const press = (inside: Dialog, name: string) => fireEvent.click(inside.getByText(name))
const type = (inside: Dialog, label: string, value: string) => fireEvent.change(inside.getByLabelText(label), { target: { value } })
const closed = () => waitFor(() => expect(screen.queryByTestId('workspace-prompt-dialog')).toBeNull())

async function makeLive(dialog: Dialog) {
  press(dialog, 'Make live')
  const asking = within(await screen.findByTestId('reason-dialog'))
  type(asking, 'Reason', 'Shorter answers')
  press(asking, 'Make live')
  await waitFor(() => expect(screen.queryByTestId('reason-dialog')).toBeNull())
}

beforeEach(() => {
  window.localStorage.clear()
  api.request.mockReset()
  servePrompt(api.request, PERSONA_AT)
})
afterEach(cleanup)

describe('the button', () => {
  it('asks for nothing until it is pressed', () => {
    show()
    expect(api.request).not.toHaveBeenCalled()
  })

  it('waits while the page behind has a change that is not words', () => {
    show({ held: true })
    expect(screen.getByText(VERSIONS_AND_TESTS)).toBeDisabled()
    expect(screen.getByTestId('versions-and-tests')).toHaveTextContent(HELD_LINE)
  })
})

describe('the dialog', () => {
  it('draws the versions with who changed them, the cases and the runs, and nothing to reset to', async () => {
    const { dialog } = await openIt()
    expect(dialog.getByText('Ada')).toBeInTheDocument()
    expect(dialog.getByLabelText('Text')).toHaveValue(DRAFT_TEXT)
    const live = within(dialog.getByTestId('version-12'))
    expect(await live.findByTestId('version-reason')).toHaveTextContent('Shorter answers on Telegram')
    expect(await dialog.findByTestId(`test-case-${CASE.id}`)).toHaveTextContent(CASE.name)
    await waitFor(() => expect(dialog.getByTestId('prompt-runs')).toHaveTextContent('Version 13'))
    expect(dialog.queryByTestId('prompt-reset')).toBeNull()
    expect(dialog.queryByTestId('prompt-names')).toBeNull()
  })

  it('opens a test run in place and comes back to the text', async () => {
    const { dialog } = await openIt()
    fireEvent.click(await dialog.findByTestId('version-latest-run'))
    expect(await dialog.findByTestId('test-run-head')).toBeInTheDocument()
    expect(dialog.queryAllByRole('link', { hidden: true })).toHaveLength(0)
    press(dialog, 'Keep editing')
    expect(await dialog.findByTestId('prompt-facts')).toBeInTheDocument()
    expect(dialog.queryByTestId('test-run-head')).toBeNull()
  })

  it('reads Auto by name and then calls the agent Auto is here', async () => {
    const at = '/api/workspace-prompts/agent_persona/44'
    servePrompt(api.request, at, {
      'GET /api/workspace-prompts/agent_persona/auto': promptAnswer({ target_id: '44', name: 'Auto' }),
    })
    const { dialog } = await openIt({ target: 'auto' })
    expect(dialog.getByTestId('version-13')).toBeInTheDocument()
    const paths = api.request.mock.calls.map(([path]) => String(path))
    expect(paths.filter((path) => path.split('/').slice(0, -1).includes('auto'))).toEqual([]) // nothing under its name
  })

  it('says a refused read’s own sentence, and Retry reads again', async () => {
    servePrompt(api.request, PERSONA_AT, { [`GET ${PERSONA_AT}`]: new Error('socket hang up') })
    show()
    fireEvent.click(screen.getByText(VERSIONS_AND_TESTS))
    const failed = within(await screen.findByTestId('workspace-prompt-failed'))
    expect(failed.getByText(READ_FAILED)).toBeInTheDocument()

    servePrompt(api.request, PERSONA_AT)
    press(failed, 'Retry')
    expect(await screen.findByTestId('prompt-text-card')).toBeInTheDocument()
  })
})

describe('words the page behind changed since', () => {
  const EDITED = { ...versionsWith(null)[1], id: 'v14', version_number: 14, content: 'Edited on the page.' }

  function editedOnThePage(versions: readonly unknown[]) {
    servePrompt(api.request, PERSONA_AT, {
      [`GET ${PERSONA_AT}`]: promptAnswer({ active_version_number: 14, content: EDITED.content }),
      [`GET ${PERSONA_AT}/versions`]: versions,
    })
  }

  it('are read when the dialog is opened again, however recent the last read', async () => {
    const { dialog } = await openIt()
    press(dialog, 'Close')
    await closed()
    editedOnThePage([EDITED])
    fireEvent.click(screen.getByText(VERSIONS_AND_TESTS))
    const again = within(await screen.findByTestId('workspace-prompt-dialog'))
    expect(await again.findByLabelText('Text')).toHaveValue(EDITED.content)
  })

  it('are said beside a draft saved before them', async () => {
    editedOnThePage([EDITED, versionsWith(null)[0]])
    const { dialog } = await openIt()
    expect(dialog.getByLabelText('Text')).toHaveValue(DRAFT_TEXT)
    expect(dialog.getByTestId('prompt-text-card')).toHaveTextContent(liveSince(14))
  })
})

describe('what the page behind gives and is told', () => {
  it('starts with the words typed there and saves them as a draft', async () => {
    const { dialog, onChanged } = await openIt({ unsavedWords: 'Be brief.' })
    expect(dialog.getByLabelText('Text')).toHaveValue('Be brief.')
    press(dialog, 'Save as draft')
    await waitFor(() => expect(sent(api.request, 'POST', `${PERSONA_AT}/versions`)).toEqual({ content: 'Be brief.', change_note: null }))
    expect(onChanged).not.toHaveBeenCalled()
  })

  it('is told once, on close, the words that went live', async () => {
    const { dialog, onChanged } = await openIt()
    await makeLive(dialog)
    expect(sent(api.request, 'POST', `${PERSONA_AT}/versions/${DRAFT_ID}/activate`)).toEqual({ reason: 'Shorter answers' })
    expect(onChanged).not.toHaveBeenCalled()
    press(dialog, 'Close')
    await closed()
    expect(onChanged).toHaveBeenCalledTimes(1)
    expect(onChanged).toHaveBeenCalledWith(DRAFT_TEXT)
  })

  it('is told nothing when nothing went live', async () => {
    const { dialog, onChanged } = await openIt()
    press(dialog, 'Close')
    await closed()
    expect(onChanged).not.toHaveBeenCalled()
  })
})

describe('closing with a text not saved', () => {
  async function typeAndClose() {
    const opened = await openIt()
    type(opened.dialog, 'Text', 'Half a thought')
    press(opened.dialog, 'Close')
    return { ...opened, asks: within(await screen.findByTestId(CLOSE_ASKS)) }
  }

  it('Stay keeps the text', async () => {
    const { dialog, asks } = await typeAndClose()
    press(asks, 'Stay')
    await waitFor(() => expect(screen.queryByTestId(CLOSE_ASKS)).toBeNull())
    expect(dialog.getByLabelText('Text')).toHaveValue('Half a thought')
  })

  it('Discard drops it', async () => {
    const { asks } = await typeAndClose()
    press(asks, 'Discard')
    await closed()
    expect(sent(api.request, 'POST', `${PERSONA_AT}/versions`)).toBeUndefined()
  })

  it('says the words typed behind stay there, or that the version that went live takes their place', async () => {
    const { dialog } = await openIt({ unsavedWords: 'Be brief.' })
    press(dialog, 'Close')
    const asks = within(await screen.findByTestId(CLOSE_ASKS))
    expect(asks.getByText(new RegExp(TYPED_BEHIND))).toBeInTheDocument()
    press(asks, 'Stay')
    await waitFor(() => expect(screen.queryByTestId(CLOSE_ASKS)).toBeNull())

    press(within(dialog.getByTestId('version-11')), 'Roll back to this')
    const reason = within(await screen.findByTestId('reason-dialog'))
    type(reason, 'Reason', 'It was better')
    press(reason, 'Roll back')
    await waitFor(() => expect(screen.queryByTestId('reason-dialog')).toBeNull())
    press(dialog, 'Close')
    expect(within(await screen.findByTestId(CLOSE_ASKS)).getByText(new RegExp(REPLACED_BEHIND))).toBeInTheDocument()
  })

  it('leaving the browser tab asks too', async () => {
    const { dialog } = await openIt()
    const leave = () => {
      const event = new Event('beforeunload', { cancelable: true })
      window.dispatchEvent(event)
      return event.defaultPrevented
    }
    expect(leave()).toBe(false)
    type(dialog, 'Text', 'Half a thought')
    await waitFor(() => expect(leave()).toBe(true))
  })

  it('gives the keyboard back to the button', async () => {
    show()
    const button = screen.getByText(VERSIONS_AND_TESTS)
    button.focus()
    fireEvent.click(button)
    const dialog = within(await screen.findByTestId('workspace-prompt-dialog'))
    await dialog.findByTestId('prompt-text-card')
    press(dialog, 'Close')
    await closed()
    await waitFor(() => expect(button).toHaveFocus())
  })

  it('Save saves the draft and closes', async () => {
    const { asks } = await typeAndClose()
    press(asks, 'Save')
    await closed()
    expect(sent(api.request, 'POST', `${PERSONA_AT}/versions`)).toEqual({ content: 'Half a thought', change_note: null })
  })
})

describe('test cases and tests', () => {
  const KEYS = ['input', 'previous_steps', 'topic']

  it('a new case gives exactly the values the prompt reads, under their plain names', async () => {
    servePrompt(api.request, PERSONA_AT, {
      [`GET ${PERSONA_AT}`]: promptAnswer({ case_keys: KEYS }), [`POST ${PERSONA_AT}/cases`]: CASE,
    })
    const { dialog } = await openIt()
    fireEvent.click(await dialog.findByText('Add a case'))
    const form = within(dialog.getByTestId('test-case-form'))
    type(form, 'Name', 'A quiet week')
    type(form, 'What the run was given', 'Sales of week 50')
    type(form, 'What the earlier steps answered', 'Nothing sold')
    type(form, '{topic}', 'sales')
    type(form, 'Must contain (one per line)', 'quiet')
    press(form, 'Save case')
    await waitFor(() => expect(sent(api.request, 'POST', `${PERSONA_AT}/cases`)).toMatchObject({
      input: { input: 'Sales of week 50', previous_steps: 'Nothing sold', topic: 'sales' },
    }))
  })

  it('an older case is fitted to what the prompt reads now', async () => {
    const old = { ...CASE, input: { input: 'Week 50', gone: 'x' } }
    servePrompt(api.request, PERSONA_AT, {
      [`GET ${PERSONA_AT}`]: promptAnswer({ case_keys: KEYS }), [`GET ${PERSONA_AT}/cases`]: [old],
      [`PUT ${PERSONA_AT}/cases/${CASE.id}`]: old,
    })
    const { dialog } = await openIt()
    const row = within(await dialog.findByTestId(`test-case-${CASE.id}`))
    press(row, 'Edit')
    press(within(dialog.getByTestId('test-case-form')), 'Save case')
    await waitFor(() => expect(sent(api.request, 'PUT', `${PERSONA_AT}/cases/${CASE.id}`)).toBeDefined())
    const { input } = sent(api.request, 'PUT', `${PERSONA_AT}/cases/${CASE.id}`) as { input: unknown }
    expect(input).toEqual({ input: 'Week 50', previous_steps: '', topic: '' })
  })

  it('says the workspace pays, and opens the run it starts in place', async () => {
    servePrompt(api.request, PERSONA_AT, { [`POST ${PERSONA_AT}/runs`]: { ...RUN_DONE, state: 'queued' } })
    const { dialog } = await openIt()
    press(dialog, 'Test')
    const asking = within(await screen.findByTestId('test-start-dialog'))
    expect(asking.getByText(/paid by this workspace/)).toBeInTheDocument()
    await asking.findByTestId('test-estimate')
    press(asking, 'Start the test')
    expect(await dialog.findByTestId('test-run-head')).toBeInTheDocument()
  })
})

describe('where the install asks for a passing test', () => {
  async function askToMakeLive(latestRun: typeof RUN_DONE | null) {
    servePrompt(api.request, PERSONA_AT, {
      [`GET ${PERSONA_AT}`]: promptAnswer({ needs_passing_test: true }), [`GET ${PERSONA_AT}/versions`]: versionsWith(latestRun),
    })
    const { dialog } = await openIt()
    press(dialog, 'Make live')
    return within(await screen.findByTestId('reason-dialog'))
  }

  it('says a draft with no test cannot go live yet', async () => {
    const asking = await askToMakeLive(null)
    expect(asking.getByTestId('reason-consequence')).toHaveTextContent(NEEDS_A_PASSING_TEST)
  })

  it('says a test with a failed case is not enough', async () => {
    const asking = await askToMakeLive(RUN_DONE)
    expect(asking.getByTestId('reason-consequence')).toHaveTextContent(NOT_PASSED)
  })

  it('says nothing more of a draft whose every case passed', async () => {
    const asking = await askToMakeLive({ ...RUN_DONE, draft_passed: 6, draft_failed: 0 })
    expect(asking.queryByTestId('reason-consequence')).toBeNull()
  })
})

describe('words nobody has changed yet, and a reader', () => {
  it('says there is no version yet and shows the words in use', async () => {
    servePrompt(api.request, PERSONA_AT, {
      [`GET ${PERSONA_AT}`]: promptAnswer({ active_version_number: null, draft_version_number: null, version_count: 0 }),
      [`GET ${PERSONA_AT}/versions`]: [], [`GET ${PERSONA_AT}/changes`]: [], [`GET ${PERSONA_AT}/runs`]: [],
    })
    const { dialog } = await openIt()
    expect(dialog.getByLabelText('Text')).toHaveValue(IN_USE)
    expect(dialog.getByText(NO_VERSION_YET_LINE)).toBeInTheDocument()
    expect(dialog.getByTestId('prompt-versions-none')).toHaveTextContent(NOTHING_CHANGED_YET)
    expect(dialog.getByTestId('prompt-facts')).toHaveTextContent(WORDS_IN_USE)
  })

  it('a reader reads all of it and changes nothing', async () => {
    const { dialog } = await openIt({ readOnly: true, unsavedWords: 'ignored' })
    expect(dialog.getByTestId('prompt-text-read')).toHaveTextContent(DRAFT_TEXT)
    for (const name of ['Save as draft', 'Test', 'Make live', 'Roll back to this', 'Delete draft', 'Add a case']) {
      expect(dialog.queryByText(name)).toBeNull()
    }
  })
})
