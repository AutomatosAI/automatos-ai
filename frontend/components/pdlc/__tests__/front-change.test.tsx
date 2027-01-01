/** /pdlc/changes/<run>: the sentence, the one loud button, what happens after it, and everything else underneath. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const member = vi.hoisted(() => ({ role: 'editor' as 'owner' | 'admin' | 'editor' | 'viewer' }))
const nav = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))
const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn(), request: vi.fn(), listGithubRepos: vi.fn() }))

vi.mock('next/navigation', () => ({ useRouter: () => nav, usePathname: () => window.location.pathname }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => {
  const useWorkspace = () => ({ workspace: { id: 'ws-1', role: member.role } })
  return { useWorkspace, useWorkspaceOptional: useWorkspace }
})
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  PlacementSlot: () => null,
  usePlacementBase: () => 'classic',
}))

import type { PdlcChangeInWords, PdlcVerdict } from '@/lib/api/pdlc-words'
import { PdlcChangePage } from '../front/change-page'
import { comeBackAfter } from './support/away'
import { ENGINEERS_WORDS, headingsInOrder, plainText } from './support/plain-page'
import { inWords, makeProof, refused, STATUS_ON } from './support/pdlc-fixtures'

beforeEach(() => {
  member.role = 'editor'
  nav.push.mockReset()
  nav.replace.mockReset()
  Object.values(api).forEach((call) => call.mockReset())
  window.history.replaceState(null, '', '/pdlc/changes/run-42')
})
afterEach(cleanup)

const SAFE = inWords({
  verdict: 'safe',
  headline: 'Ready to approve',
  why: 'None of its 48 tests failed.',
  checked: [
    { key: 'tests', state: 'ok', text: 'None of its 48 tests failed', items: [] },
    { key: 'security', state: 'unknown', text: 'Nobody has looked for security problems.', items: [] },
  ],
  next: ['You approve it', 'It goes live'],
  approve: { may: true, card_id: 77, why_not: null, still_needed: 1, does: 'Approving merges it into the app.', answer: 'yes', confirm_not_author: false },
  check_again: { may: true, why_not: null },
})
const NOT_YET = inWords({
  send_back: { may: true, to: 'Sam', why_not: null, preview: 'This change is not ready.\n- Signing in with a saved password', sent_at: null },
  check_again: { may: true, why_not: null },
})

async function open(words: PdlcChangeInWords | null, pollMs = 60_000) {
  api.get.mockImplementation(async (path: string) => {
    if (path.startsWith('/api/v1/pdlc/changes/run-42')) return makeProof({ in_words: words })
    throw new Error(`Unexpected GET ${path}`)
  })
  render(<PdlcChangePage runId="run-42" pollMs={pollMs} />)
  await waitFor(() => expect(screen.queryByText('Loading this change')).toBeNull())
  await screen.findByRole('heading', { level: 1 })
}
const bar = () => screen.queryByTestId('change-buttons')
const buttons = () => (bar() ? within(bar() as HTMLElement).getAllByRole('button') : [])
const names = () => buttons().map((button) => button.textContent)
/** What a screen reader is told when the result changes: the first status on the page. */
const said = () => screen.getAllByRole('status')[0].textContent
const isLoud = (button: HTMLElement) => /(^| )bg-primary( |$)/.test(button.className)
const answered = (cardId: number) => `/api/workflow-runs/run-42/cards/${cardId}/answer`

describe('what the page says', () => {
  it.each<PdlcVerdict>(['safe', 'not_yet', 'checking', 'could_not_check', 'finished', 'stopped'])(
    "prints the server's words for %s and none of its own", async (verdict) => {
      await open(inWords({ verdict, headline: `Headline of ${verdict}`, why: `Why ${verdict}.`, next: [`Then ${verdict}`] }))
      expect(screen.getByRole('heading', { level: 1, name: 'Add card payments' })).toBeTruthy()
      const result = within(screen.getByRole('region', { name: 'Result' }))
      expect(result.getByRole('heading', { level: 2, name: `Headline of ${verdict}` })).toBeTruthy()
      expect(result.getByText(`Why ${verdict}.`)).toBeTruthy()
      expect(said()).toBe(`Headline of ${verdict}`)
      expect(within(screen.getByRole('region', { name: 'What happens next' })).getAllByRole('listitem').map((li) => li.textContent)).toEqual([`Then ${verdict}`])
      if (verdict !== 'safe') expect(plainText()).not.toMatch(/safe to release/i)
    })

  it('says what was checked, with the names of what failed, in order, and keeps engineers words among the details', async () => {
    await open(NOT_YET)
    const checked = within(screen.getByRole('region', { name: 'What we checked' }))
    expect(checked.getByText('46 tests passed, 2 failed')).toBeTruthy()
    expect(checked.getByText('Signing in with a saved password')).toBeTruthy()
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
    expect(plainText()).not.toContain('a'.repeat(12))
    const details = screen.getByText('Details for engineers').closest('details') as HTMLDetailsElement
    expect(details.open).toBe(false)
    expect(within(details).getByTestId('pdlc-check-section')).toBeTruthy()
    expect(headingsInOrder()).toBe(true)
  })

  it('says there is no summary when there is none, and opens the details', async () => {
    await open(null)
    expect(screen.getByText(/^There is no summary of this change\./)).toBeTruthy()
    expect(bar()).toBeNull()
    expect((screen.getByText('Details for engineers').closest('details') as HTMLDetailsElement).open).toBe(true)
  })

  it('says so when it could not be loaded, and loads on Try again', async () => {
    api.get.mockRejectedValueOnce(refused(500, 'Internal Server Error'))
    render(<PdlcChangePage runId="run-42" />)
    const again = await screen.findByRole('button', { name: 'Try again' })
    expect(screen.getByRole('alert').textContent).toContain('Could not load this change.')
    api.get.mockResolvedValue(makeProof({ in_words: SAFE }))
    fireEvent.click(again)
    expect(await screen.findByRole('heading', { level: 2, name: 'Ready to approve' })).toBeTruthy()
  })

  it('asks again while the check runs, and says the result aloud when there is one', async () => {
    await open(inWords({ verdict: 'checking', headline: 'Being checked', why: '' }), 5)
    expect(said()).toBe('Being checked')
    api.get.mockResolvedValue(makeProof({ in_words: SAFE }))
    await waitFor(() => expect(said()).toBe('Ready to approve'))
    const then = api.get.mock.calls.length
    await new Promise((resolve) => setTimeout(resolve, 40))
    expect(api.get.mock.calls.length).toBe(then)
  })

  it('never says safe about a version that was replaced while the check ran', async () => {
    const checking = makeProof({ in_words: inWords({ verdict: 'checking', headline: 'Checking it now', why: '' }) })
    const replaced = makeProof({ in_words: inWords({ headline: "Don't release this yet", why: 'There is a newer version.' }) })
    let ended = false
    api.get.mockImplementation(async (path: string) => {
      if (!ended) return checking
      return path.includes('check_latest=false') ? makeProof({ in_words: SAFE }) : replaced
    })
    const said: string[] = []
    render(<PdlcChangePage runId="run-42" pollMs={5} />)
    const watch = new MutationObserver(() => said.push(document.body.textContent ?? ''))
    watch.observe(document.body, { childList: true, subtree: true, characterData: true })
    await screen.findByRole('heading', { level: 2, name: 'Checking it now' })
    ended = true
    expect(await screen.findByText('There is a newer version.')).toBeTruthy()
    watch.disconnect()
    expect(said.join(' ')).not.toContain('Ready to approve')
  })

  it.each(['#scorecard', '#spec'])('opens the details for a link to %s', async (hash) => {
    window.history.replaceState(null, '', `/pdlc/changes/run-42${hash}`)
    const scrolled = vi.fn()
    Element.prototype.scrollIntoView = scrolled
    await open(SAFE)
    const part = document.querySelector(hash) as HTMLElement
    expect(part.closest('details')?.open).toBe(true)
    expect(scrolled.mock.contexts).toEqual([part])
  })
})

describe('approving', () => {
  it('is the loud button of a safe change, says what it does, and asks for nothing else', async () => {
    await open(SAFE)
    expect(names()).toEqual(['Approve', "Don't approve"])
    expect(buttons().filter(isLoud).map((one) => one.textContent)).toEqual(['Approve'])
    expect(screen.getByText('Approving merges it into the app.')).toBeTruthy()
    expect(within(screen.getByRole('region', { name: 'Result' })).queryByRole('checkbox')).toBeNull()

    api.post.mockResolvedValue({})
    api.get.mockResolvedValue(makeProof({ in_words: inWords({ verdict: 'finished', why: 'It is in the app now.', next: ['It is released tonight'] }) }))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    const title = await screen.findByRole('heading', { level: 1, name: 'Approved' })
    expect(api.post).toHaveBeenCalledWith(answered(77), { answer: 'yes', reason: undefined, not_an_author: undefined })
    expect(screen.getByText('It is in the app now.')).toBeTruthy()
    expect(screen.getByText('It is released tonight')).toBeTruthy()
    expect(document.activeElement).toBe(title)
    expect(screen.getByRole('link', { name: 'Back to Apps' })).toHaveAttribute('href', '/pdlc')
    fireEvent.click(screen.getByRole('button', { name: 'See this change' }))
    expect(screen.getByRole('heading', { level: 1, name: 'Add card payments' })).toBeTruthy()
  })

  it('is not said to be saved when it was not', async () => {
    await open(SAFE)
    api.post.mockRejectedValue(refused(409, 'Someone else has answered this already.'))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(await screen.findByText(/Someone else has answered this already\./)).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Approved' })).toBeNull()
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Approve' }).disabled).toBe(false)
  })

  it('that was saved but could not be read again claims nothing about what comes next', async () => {
    await open(SAFE)
    api.post.mockResolvedValue({})
    api.get.mockRejectedValue(refused(500, 'Internal Server Error'))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'Approved' })).toBeTruthy()
    expect(screen.getByText('Your answer is saved.')).toBeTruthy()
    expect(screen.queryByRole('region', { name: 'What happens next' })).toBeNull()
  })

  it('can be declined, with a reason or without', async () => {
    await open(SAFE)
    api.post.mockResolvedValue({})
    fireEvent.click(screen.getByRole('button', { name: "Don't approve" }))
    const reason = screen.getByLabelText('Why not? You can leave this empty.')
    expect(document.activeElement).toBe(reason)
    fireEvent.change(reason, { target: { value: ' Wrong colour ' } })
    fireEvent.click(screen.getByRole('button', { name: "Yes, don't approve" }))
    expect(await screen.findByRole('heading', { level: 1, name: 'Not approved' })).toBeTruthy()
    expect(api.post).toHaveBeenCalledWith(answered(77), { answer: 'no', reason: 'Wrong colour' })
  })

  it("is never offered to someone it isn't for: they see the server's reason", async () => {
    await open({ ...SAFE, approve: { ...SAFE.approve, may: false, why_not: 'Priya has to approve this.' }, check_again: { may: false, why_not: null } })
    expect(bar()).toBeNull()
    expect(screen.getByText('Priya has to approve this.')).toBeTruthy()
  })

  it('and every other button stay away from someone who may only look', async () => {
    member.role = 'viewer'
    await open({ ...SAFE, send_back: NOT_YET.send_back })
    expect(bar()).toBeNull()
    expect(screen.getByTestId('read-only-line').textContent).toContain('Ask an owner or admin')
    expect(screen.getByRole('heading', { level: 2, name: 'Ready to approve' })).toBeTruthy()
  })
})

describe('a plan to agree', () => {
  const card = { card_id: 501, step: 'agree-approval', from: 'an editor', yours: true, why_not: null, does: '', opened: '2026-12-25T18:00:00Z' }
  const agreement = { state: 'done', clear: true, cannot_do: false, question: '', acceptance_criteria: 'A full day is greyed out.', plan: 'Add a calendar.', approved: false, approval_state: 'waiting', pending_card: card }
  const words = inWords({
    verdict: 'checking', headline: 'Agree what to build first',
    approve: { may: true, card_id: 501, why_not: null, still_needed: 1, does: 'We start building it, from this plan.', answer: 'done', confirm_not_author: false },
  })

  it('can be read before the button, and is never called an approval', async () => {
    api.get.mockResolvedValue(makeProof({ agreement, in_words: words }))
    render(<PdlcChangePage runId="run-42" />)
    const plan = within(await screen.findByRole('region', { name: 'The plan' }))
    expect(plan.getByText('A full day is greyed out.')).toBeTruthy()
    expect(plan.getByText('Add a calendar.')).toBeTruthy()
    expect(headingsInOrder()).toBe(true)
    expect(names()).toEqual(['Agree to the plan', "Don't agree"])
    expect(buttons().filter(isLoud).map((one) => one.textContent)).toEqual(['Agree to the plan'])

    api.post.mockResolvedValue({})
    fireEvent.click(screen.getByRole('button', { name: 'Agree to the plan' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'Plan agreed' })).toBeTruthy()
    expect(screen.queryByText('Approved')).toBeNull()
  })

  it('has no button when it has to be answered somewhere else', async () => {
    api.get.mockResolvedValue(makeProof({ agreement, in_words: { ...words, approve: { ...words.approve, answer: null } } }))
    render(<PdlcChangePage runId="run-42" />)
    await screen.findByRole('region', { name: 'The plan' })
    expect(bar()).toBeNull()
  })
})

describe('a change that is not safe', () => {
  it('is sent back in one press, after which the page says so', async () => {
    await open(NOT_YET)
    expect(names()).toEqual(['Send back to Sam', 'Check again'])
    expect(buttons().filter(isLoud).map((one) => one.textContent)).toEqual(['Send back to Sam'])
    expect(screen.getByTestId('send-back-preview').textContent).toContain('- Signing in with a saved password')

    api.post.mockResolvedValue(makeProof({ in_words: inWords({ send_back: { may: false, to: 'Sam', why_not: null, preview: '', sent_at: '2020-03-05T10:00:00Z' } }) }))
    fireEvent.change(screen.getByLabelText(/^Add a note/), { target: { value: ' Try the old password ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send back to Sam' }))
    expect(await screen.findByText(/^Sent back to Sam on 5 March 2020 at/)).toBeTruthy()
    expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/changes/run-42/send-back', { note: 'Try the old password' })
    expect(bar()).toBeNull()
  })

  it('that GitHub refused is not said to be sent, and the note stays', async () => {
    await open(NOT_YET)
    api.post.mockRejectedValue(refused(502, 'GitHub did not accept the comment.'))
    fireEvent.change(screen.getByLabelText(/^Add a note/), { target: { value: 'Look at this' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send back to Sam' }))
    expect((await screen.findByText(/It was not sent back\.|GitHub did not accept the comment\./)).closest('[role="alert"]')).toBeTruthy()
    expect(screen.getByLabelText<HTMLTextAreaElement>(/^Add a note/).value).toBe('Look at this')
    expect(screen.queryByText(/^Sent back to/)).toBeNull()
  })

  it('may still be approved by who may, but quietly', async () => {
    await open({ ...NOT_YET, approve: { ...SAFE.approve } })
    expect(names()).toEqual(['Send back to Sam', 'Approve', 'Check again'])
    expect(buttons().filter(isLoud)).toHaveLength(1)
  })
})

it('keeps the buttons at the foot of a phone screen, however long the page is', async () => {
  await open(SAFE)
  expect(bar()?.className).toMatch(/(^| )fixed( |$)/)
  expect(bar()?.className).toContain('bottom-0')
  expect(bar()?.className).toContain('sm:static')
})

describe('an approval that is not the last one', () => {
  const twice = { ...SAFE, approve: { ...SAFE.approve, still_needed: 2 } }
  const after = (still_needed: number) => makeProof({ in_words: inWords({ verdict: 'safe', headline: 'Ready to approve', approve: { ...SAFE.approve, may: false, why_not: 'You said yes already.', still_needed } }) })

  it.each([[1, 'One more is needed.'], [2, 'Two more are needed.']])('is never called approved while %i more must', async (left, words) => {
    await open(twice)
    api.post.mockResolvedValue({})
    api.get.mockResolvedValue(after(left))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(await screen.findByRole('heading', { level: 1, name: `Your approval is saved. ${words}` })).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Approved' })).toBeNull()
  })

  it('is when someone else gave the other one meanwhile', async () => {
    await open(twice)
    api.post.mockResolvedValue({})
    api.get.mockResolvedValue(after(0))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'Approved' })).toBeTruthy()
  })

  it('says only what is known when the change could not be read again', async () => {
    await open(twice)
    api.post.mockResolvedValue({})
    api.get.mockRejectedValue(refused(500, 'Internal Server Error'))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'Your approval is saved' })).toBeTruthy()
  })
})

describe('which button is loud, and why one is missing', () => {
  const louds = () => buttons().filter(isLoud).map((one) => one.textContent)
  const refusedBack = { ...NOT_YET.send_back, may: false, preview: '', why_not: 'Sam has no GitHub name here.' }

  it('is never Approve on a change that is not safe', async () => {
    await open({ ...NOT_YET, approve: SAFE.approve, send_back: refusedBack })
    expect(names()).toContain('Approve')
    expect(louds()).toEqual(['Check again'])
    expect(screen.getByText('Sam has no GitHub name here.')).toBeTruthy()
  })

  it('is Check again when we could not check: that is not the fault of who made it', async () => {
    await open({ ...NOT_YET, verdict: 'could_not_check' })
    expect(names()).toEqual(['Check again', 'Send back to Sam'])
    expect(louds()).toEqual(['Check again'])
  })

  it.each<PdlcVerdict>(['safe', 'finished'])('is not Check again on a change that is %s and waits for someone else', async (verdict) => {
    await open({ ...SAFE, verdict, approve: { ...SAFE.approve, may: false, why_not: 'You said yes already. It needs one more person.' } })
    expect(names()).toEqual(['Check again'])
    expect(louds()).toEqual([])
  })

  it('links to the check that took the place of this one', async () => {
    await open({ ...NOT_YET, newest: { href: '/pdlc/changes/run-43', label: 'Open the newest check' } })
    expect(screen.getByRole('link', { name: 'Open the newest check' }).getAttribute('href')).toBe('/pdlc/changes/run-43')
  })

  it('is not Approve for engineers either, when the top of the page says why nobody can', async () => {
    const card = { card_id: 77, step: 'approve', from: 'an editor', yours: true, why_not: null, still_needed: 1, does: '', opened: null, unlinked_authors: [], asker_may: true }
    const shown = (approve: PdlcChangeInWords['approve']) => {
      const proof = makeProof({ in_words: { ...SAFE, approve } })
      api.get.mockResolvedValue({ ...proof, approvals: { ...proof.approvals, pending: [card] } })
      cleanup()
      render(<PdlcChangePage runId="run-42" />)
      return screen.findByRole('region', { name: 'Approvals and GitHub check', hidden: true })
    }
    const inPart = async (approve: PdlcChangeInWords['approve']) => within(await shown(approve)).getAllByRole('button', { hidden: true }).map((one) => one.textContent)
    expect(await inPart(SAFE.approve)).toEqual(['Approve', "Don't approve"])
    expect(await inPart({ ...SAFE.approve, may: false, why_not: 'It was sent back.' })).toEqual(["Don't approve"])
  })

  it('is none once it is sent back: the next step is not ours', async () => {
    await open(inWords({ send_back: { ...refusedBack, why_not: null, sent_at: '2020-03-05T10:00:00Z' }, check_again: { may: true, why_not: null } }))
    expect(names()).toEqual(['Check again'])
    expect(louds()).toEqual([])
  })

  it.each<PdlcVerdict>(['not_yet', 'could_not_check'])('says why it cannot be sent back, not why it cannot be approved, for %s', async (verdict) => {
    await open(inWords({ verdict, approve: { ...SAFE.approve, may: false, why_not: 'Nobody can approve this.' }, send_back: refusedBack }))
    expect(screen.getByText('Sam has no GitHub name here.')).toBeTruthy()
    expect(screen.queryByText('Nobody can approve this.')).toBeNull()
  })
})

it.each([
  ['Send back to Sam', 'It was not sent back.'],
  ['Check again', 'The new check did not start.'],
])('draws a refused %s among the buttons, where someone on a phone is looking', async (button) => {
  await open(NOT_YET)
  api.post.mockRejectedValue(refused(409, 'Not now.'))
  fireEvent.click(screen.getByRole('button', { name: button }))
  await waitFor(() => expect(within(bar() as HTMLElement).getByRole('alert').textContent).toContain('Not now.'))
})

it('leads to its ticket in the plain part', async () => {
  await open({ ...SAFE, ticket: { href: '/tasks/42', label: 'Open the ticket' } })
  const link = screen.getByRole('link', { name: 'Open the ticket' })
  expect(link).toHaveAttribute('href', '/tasks/42')
  expect(link.closest('details')).toBeNull()
})

it.each<[PdlcVerdict, RegExp]>([
  ['safe', /^Customer Portal\. Made by Sam, checked on 14 December 2020 at/],
  ['stopped', /^Customer Portal\. Made by Sam\. Last update on 14 December 2020 at/],
])('says of %s when it was last heard of, never as when it was made', async (verdict, words) => {
  await open(inWords({ verdict, at: '2020-12-14T10:00:00Z' }))
  expect(screen.getByText(words)).toBeTruthy()
})

it('promises to send what we found, which is not always a failure', async () => {
  await open({ ...NOT_YET, verdict: 'could_not_check' })
  expect(screen.getByText(/with what we found, for Sam to read\.$/)).toBeTruthy()
  expect(plainText()).not.toContain('with what failed')
})

describe('sending back what someone else sent back first', () => {
  const sent = (sent_by: string) => inWords({ send_back: { may: false, to: 'Sam', why_not: null, preview: '', sent_at: '2020-03-05T10:00:00Z', sent_by } })

  it('says who did, and that this note is not there, and keeps it to copy', async () => {
    await open(NOT_YET)
    fireEvent.change(screen.getByLabelText(/^Add a note/), { target: { value: 'Try the old password' } })
    api.post.mockResolvedValue({ ...makeProof({ in_words: sent('Priya') }), note_added: false })
    fireEvent.click(screen.getByRole('button', { name: 'Send back to Sam' }))
    expect(await screen.findByText(/^Sent back to Sam by Priya on 5 March 2020 at/)).toBeTruthy()
    expect(screen.getByText('Priya sent it back first, so your note was not added. You can copy it from here.')).toBeTruthy()
    expect(screen.getByLabelText<HTMLTextAreaElement>('Your note').value).toBe('Try the old password')
  })

  it.each([['the note was added', 'A note', true], ['there was no note', '', false]])('says nothing of a note when %s', async (_why, note, note_added) => {
    await open(NOT_YET)
    fireEvent.change(screen.getByLabelText(/^Add a note/), { target: { value: note } })
    api.post.mockResolvedValue({ ...makeProof({ in_words: sent('Alex') }), note_added })
    fireEvent.click(screen.getByRole('button', { name: 'Send back to Sam' }))
    await screen.findByText(/^Sent back to Sam by Alex/)
    expect(screen.queryByText(/your note was not added/)).toBeNull()
  })
})

it('gives the keyboard back to the button that opened the form', async () => {
  await open(SAFE)
  fireEvent.click(screen.getByRole('button', { name: "Don't approve" }))
  fireEvent.click(screen.getByRole('button', { name: 'Go back' }))
  expect(document.activeElement).toBe(screen.getByRole('button', { name: "Don't approve" }))
})

it('calls saying no the same in both parts', async () => {
  const card = { card_id: 77, step: 'approve', from: 'an admin', yours: true, why_not: null, still_needed: 1, asker_may: true, unlinked_authors: [], policy_at_time: null, opened: null }
  api.get.mockResolvedValue(makeProof({ in_words: SAFE, approvals: { completed: [], pending: [card], unlinked_authors: [] } }))
  render(<PdlcChangePage runId="run-42" />)
  expect(await screen.findAllByRole('button', { name: "Don't approve", hidden: true })).toHaveLength(2)
  expect(screen.queryByRole('button', { name: 'Refuse', hidden: true })).toBeNull()
})

it.each([[59_000, false], [60_000, true]])('when someone comes back after %i ms, reads it again: %s, and keeps what was typed', async (away, again) => {
  await open(NOT_YET)
  fireEvent.change(screen.getByLabelText(/^Add a note/), { target: { value: 'Half a sentence' } })
  const before = api.get.mock.calls.length
  await comeBackAfter(away)
  expect(api.get.mock.calls.length > before).toBe(again)
  expect(screen.getByLabelText<HTMLTextAreaElement>(/^Add a note/).value).toBe('Half a sentence')
})

it('has an empty line for what is said aloud before there is anything to say', async () => {
  let answer: (proof: unknown) => void = () => undefined
  api.get.mockReturnValue(new Promise((resolve) => { answer = resolve }))
  render(<PdlcChangePage runId="run-42" />)
  const line = document.querySelector('p[role="status"].sr-only') as HTMLElement
  expect(line.textContent).toBe('')
  answer(makeProof({ in_words: SAFE }))
  await waitFor(() => expect(line.textContent).toBe('Ready to approve'))
  expect(line.isConnected).toBe(true)
})

it('offers no new check while checks are switched off, and says so', async () => {
  api.get.mockResolvedValue(makeProof({ in_words: NOT_YET }))
  render(<PdlcChangePage runId="run-42" status={{ ...STATUS_ON, sandboxes_enabled: false }} />)
  expect(await screen.findByText(/^Checks are switched off on this installation/)).toBeTruthy()
  expect(names()).toEqual(['Send back to Sam'])
})

describe('what is on its way when someone comes back', () => {
  it('does not bring back the page from before it was sent back', async () => {
    await open(NOT_YET)
    let late: (proof: unknown) => void = () => undefined
    api.get.mockImplementation(() => new Promise((resolve) => { late = resolve }))
    comeBackAfter(120_000)
    await waitFor(() => expect(api.get.mock.calls.length).toBeGreaterThan(1))
    api.post.mockResolvedValue(makeProof({ in_words: inWords({ headline: 'Sent back to Sam', send_back: { may: false, to: 'Sam', why_not: null, preview: '', sent_at: '2020-03-05T10:00:00Z' } }) }))
    fireEvent.click(screen.getByRole('button', { name: 'Send back to Sam' }))
    expect(await screen.findByRole('heading', { level: 2, name: 'Sent back to Sam' })).toBeTruthy()
    await act(async () => late(makeProof({ in_words: NOT_YET })))
    expect(screen.getByRole('heading', { level: 2, name: 'Sent back to Sam' })).toBeTruthy()
  })

  it('keeps the reason someone types when nobody can say yes any more: saying no stays possible', async () => {
    await open(SAFE)
    fireEvent.click(screen.getByRole('button', { name: "Don't approve" }))
    fireEvent.change(screen.getByRole('textbox', { name: /^Why not/ }), { target: { value: 'Wrong colour' } })
    api.get.mockResolvedValue(makeProof({ in_words: { ...SAFE, verdict: 'could_not_check', approve: { ...SAFE.approve, may: false, why_not: 'We could not ask GitHub.' } } }))
    comeBackAfter(120_000)
    expect(await screen.findByText('We could not ask GitHub.')).toBeTruthy()
    expect((screen.getByRole('textbox', { name: /^Why not/ }) as HTMLTextAreaElement).value).toBe('Wrong colour')
  })
})
