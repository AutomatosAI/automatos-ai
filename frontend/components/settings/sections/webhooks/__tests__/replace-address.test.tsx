/**
 * PRD-293 US-409 (D22) — Settings → Webhooks → Replace address.
 *
 * Drawn at the foot of the side column for a person who may manage the workspace, never in a read-only section.
 * Its confirm lists, from the preview, each channel (given the new address by Automatos, or the step the person
 * takes), each other holder the workspace's settings name, and the sentence on what Automatos cannot know of. The
 * preview is read when the confirm opens, never before, and the confirm's button waits until it answers. A
 * preview that did not load says why, with Retry, and offers no confirm. Replace runs through `useStepUp`; its
 * answer shows the new address once with Copy, each channel's outcome, and that the old address stopped working;
 * a failed channel says so while the replace stands. A closed sign-in prompt and the hourly limit say that
 * nothing was replaced (the limit, when to try again). The workspace is read again once the answer is closed,
 * and the section keeps showing the answered address until that read gives it back.
 *
 * The client module is a double; step-up is a pass-through that counts its runs (its own flow is
 * api-keys-step-up.test.tsx's), and `themeErrorMessage` is the real one.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const workspaceState = vi.hoisted(() => ({
  current: null as Record<string, unknown> | null,
  refresh: vi.fn(),
}))
const client = vi.hoisted(() => ({ preview: vi.fn(), replace: vi.fn() }))
const stepUp = vi.hoisted(() => ({ wrapped: [] as unknown[], runs: 0, cancel: false }))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: workspaceState.current, isLoading: false, refreshWorkspace: workspaceState.refresh }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/webhooks',
}))
vi.mock('@/lib/settings/webhook-address', () => ({
  previewWebhookAddressReplace: client.preview,
  replaceWebhookAddress: client.replace,
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/lib/theme-host/api', async (importOriginal) => {
  const real = await importOriginal<typeof import('@/lib/theme-host/api')>()
  return {
    ...real,
    useStepUp: (action: (...args: unknown[]) => Promise<unknown>) => {
      stepUp.wrapped.push(action)
      return async (...args: unknown[]) => {
        stepUp.runs += 1
        if (stepUp.cancel) throw Object.assign(new Error('closed'), { code: real.STEP_UP_CANCELLED_CODE })
        return action(...args)
      }
    },
  }
})

import { STEP_UP_CANCELLED_MESSAGE } from '@/lib/theme-host/api'
import {
  COPY_ADDRESS, NOT_REPLACED, OLD_ADDRESS_STOPPED, OUTCOME_WORDS, PREVIEW_FAILED, REPLACE_ACTION, REPLACE_CONFIRM,
  REPLACE_INTRO, REPLACE_READING, REPLACE_STANDS, REPLACE_TICK, RESULT_DONE, limitedLine,
} from '../copy'
import { forgetReplacedAddress } from '../use-shown-address'
import { WebhooksSection } from '../webhooks-section'

const ADDRESS = 'https://api.example.test/api/webhooks/ws/the-old-key'
const NEW_KEY = 'replaced-key-for-the-test'
const NEW_ADDRESS = `https://api.example.test/api/webhooks/ws/${NEW_KEY}`
const SLACK_STEP = "Copy its new address from Channels into your Slack app's Event Subscriptions."
const OUTSIDE = 'Anything else you gave the address to, such as a script or an outside service, stops reaching ' +
  'this workspace until you give it the new address.'
const ELSEWHERE = "A WhatsApp bot set up in the workspace's older integration settings: give WhatsApp the new address."
const LIMITED_SENTENCE = 'The address can be replaced 5 times an hour in a workspace. Try again later.'

const PREVIEW = {
  channels: [
    { id: 'ch-tg', platform: 'telegram', name: 'Telegram', re_registers: true, step: null },
    { id: 'ch-slack', platform: 'slack', name: 'Slack', re_registers: false, step: SLACK_STEP },
  ],
  elsewhere: [ELSEWHERE],
  outside: OUTSIDE,
}

function replaced(telegram: 're_registered' | 'failed', note: string) {
  return {
    channels: [
      { id: 'ch-tg', platform: 'telegram', name: 'Telegram', outcome: telegram, note },
      { id: 'ch-slack', platform: 'slack', name: 'Slack', outcome: 'must_reconnect', note: SLACK_STEP },
    ],
    webhook_url: NEW_ADDRESS,
    webhook_key: NEW_KEY,
  }
}
const REPLACED = replaced('re_registered', 'Telegram was given the new address.')

function workspace(role: string) {
  return { id: 'ws-1', name: 'Acme', slug: 'acme', plan: 'basic', role, planLimits: {}, webhookUrl: ADDRESS }
}

function renderSection(readOnly = false) {
  return render(<WebhooksSection isOperator={false} readOnly={readOnly} />)
}

/** Opens the confirm; its own preview read is still out. */
function openConfirmNow() {
  fireEvent.click(screen.getByRole('button', { name: REPLACE_ACTION }))
  return within(screen.getByTestId('confirm-with-tick'))
}

/** Opens the confirm and waits for its preview to answer. */
async function openConfirm() {
  const box = openConfirmNow()
  await box.findByText(REPLACE_INTRO)
  return box
}

async function confirmReplace() {
  const box = await openConfirm()
  fireEvent.click(box.getByRole('checkbox', { name: REPLACE_TICK }))
  fireEvent.click(box.getByRole('button', { name: REPLACE_CONFIRM }))
  return box
}

function limitedError(retryAfter?: string) {
  const headers = retryAfter === undefined ? {} : { headers: new Headers({ 'Retry-After': retryAfter }) }
  return Object.assign(new Error(LIMITED_SENTENCE), { status: 429, body: { detail: LIMITED_SENTENCE }, ...headers })
}

beforeEach(() => {
  forgetReplacedAddress()
  workspaceState.current = workspace('admin')
  workspaceState.refresh.mockReset()
  client.preview.mockReset()
  client.preview.mockResolvedValue(PREVIEW)
  client.replace.mockReset()
  stepUp.wrapped = []
  stepUp.runs = 0
  stepUp.cancel = false
})
afterEach(() => {
  cleanup()
})

describe('Settings → Webhooks → Replace address: who has it', () => {
  it('is not drawn for a read-only person, and nothing is read for it', () => {
    renderSection(true)

    expect(screen.queryByTestId('webhook-replace')).toBeNull()
    expect(screen.queryByRole('button', { name: REPLACE_ACTION })).toBeNull()
    expect(client.preview).not.toHaveBeenCalled()
  })

  it('is not drawn for a role that may not manage the workspace', () => {
    workspaceState.current = workspace('viewer')
    renderSection()

    expect(screen.queryByRole('button', { name: REPLACE_ACTION })).toBeNull()
    expect(client.preview).not.toHaveBeenCalled()
  })

  it('is drawn for a manager, and reads no preview until its confirm opens', () => {
    renderSection()

    expect(screen.getByRole('button', { name: REPLACE_ACTION })).toBeEnabled()
    expect(client.preview).not.toHaveBeenCalled()
  })
})

describe('Settings → Webhooks → Replace address: the confirm', () => {
  it('reads the preview once when it opens, and its button waits until the preview answers', async () => {
    let answer: (preview: typeof PREVIEW) => void = () => {}
    client.preview.mockReturnValueOnce(new Promise((resolve) => { answer = resolve }))
    renderSection()
    const box = openConfirmNow()

    expect(client.preview).toHaveBeenCalledTimes(1)
    expect(box.getByText(REPLACE_READING)).toBeInTheDocument()
    fireEvent.click(box.getByRole('checkbox', { name: REPLACE_TICK }))
    expect(box.getByRole('button', { name: REPLACE_CONFIRM })).toBeDisabled()

    answer(PREVIEW)
    expect(await box.findByText(REPLACE_INTRO)).toBeInTheDocument()
    expect(box.getByRole('button', { name: REPLACE_CONFIRM })).toBeEnabled()
    expect(client.preview).toHaveBeenCalledTimes(1)
    expect(client.replace).not.toHaveBeenCalled()
  })

  it('lists each channel from the preview, the other holders and the outside sentence', async () => {
    renderSection()
    const box = await openConfirm()

    const items = within(box.getByTestId('confirm-changes')).getAllByRole('listitem').map((item) => item.textContent)
    expect(items).toEqual(['Telegram: given the new address by Automatos.', `Slack: ${SLACK_STEP}`, ELSEWHERE])
    expect(box.getByText(OUTSIDE)).toBeInTheDocument()
    expect(box.getByTestId('confirm-changes').textContent).not.toMatch(/reconnect/i)
    expect(box.getByRole('button', { name: REPLACE_CONFIRM })).toBeDisabled()
    expect(client.replace).not.toHaveBeenCalled()
  })

  it('a preview that did not load says why with Retry and offers no confirm; Retry reads it again', async () => {
    const refused = Object.assign(new Error('Workspace permission denied'), {
      status: 403, body: { detail: 'Workspace permission denied' },
    })
    client.preview.mockRejectedValueOnce(refused)
    renderSection()
    openConfirmNow()

    const failed = within(await screen.findByTestId('webhook-replace-failed'))
    expect(failed.getByRole('alert')).toHaveTextContent(`${PREVIEW_FAILED} Workspace permission denied`)
    expect(screen.queryByRole('button', { name: REPLACE_ACTION })).toBeNull()
    expect(screen.queryByTestId('confirm-with-tick')).toBeNull()

    fireEvent.click(failed.getByRole('button', { name: 'Retry' }))
    expect(client.preview).toHaveBeenCalledTimes(2)
    await waitFor(() => expect(screen.getByRole('button', { name: REPLACE_ACTION })).toBeEnabled())
    expect(screen.queryByTestId('webhook-replace-failed')).toBeNull()
  })

  it('a preview that failed on the server says our line only', async () => {
    client.preview.mockRejectedValueOnce(Object.assign(new Error('Internal Server Error'), { status: 500 }))
    renderSection()
    openConfirmNow()

    const failed = within(await screen.findByTestId('webhook-replace-failed'))
    expect(failed.getByRole('alert').textContent).toBe(PREVIEW_FAILED)
  })
})

describe('Settings → Webhooks → Replace address: replacing', () => {
  it('runs through the step-up wrapper and shows the new address once, with each channel\'s outcome', async () => {
    client.replace.mockResolvedValue(REPLACED)
    renderSection()
    await confirmReplace()

    const result = within(await screen.findByTestId('webhook-replace-result'))
    expect(stepUp.wrapped).toContain(client.replace)
    expect(stepUp.runs).toBe(1)
    expect(client.replace).toHaveBeenCalledOnce()
    expect(result.getAllByDisplayValue(NEW_ADDRESS)).toHaveLength(1)
    expect(result.getByRole('button', { name: COPY_ADDRESS })).toBeInTheDocument()
    expect(result.getByText(OLD_ADDRESS_STOPPED)).toBeInTheDocument()
    const telegram = result.getByTestId('webhook-replace-outcome-ch-tg')
    expect(telegram).toHaveTextContent(OUTCOME_WORDS.re_registered)
    expect(telegram).toHaveTextContent('Telegram was given the new address.')
    const slack = result.getByTestId('webhook-replace-outcome-ch-slack')
    expect(slack).toHaveTextContent(OUTCOME_WORDS.must_reconnect)
    expect(slack).toHaveTextContent(SLACK_STEP)
    expect(slack.textContent).not.toMatch(/reconnect/i)
    expect(result.queryByText(REPLACE_STANDS)).toBeNull()
    expect(screen.queryByTestId('confirm-with-tick')).toBeNull()
    expect(screen.queryByDisplayValue(ADDRESS)).toBeNull()
  })

  it('a channel whose step failed is shown as failed, and the new address is still shown', async () => {
    client.replace.mockResolvedValue(replaced('failed', 'Telegram could not be given the new address. Reconnect it in Channels.'))
    renderSection()
    await confirmReplace()

    const result = within(await screen.findByTestId('webhook-replace-result'))
    const telegram = result.getByTestId('webhook-replace-outcome-ch-tg')
    expect(telegram).toHaveAttribute('data-outcome', 'failed')
    expect(telegram).toHaveTextContent(OUTCOME_WORDS.failed)
    expect(telegram).toHaveTextContent('Telegram could not be given the new address.')
    expect(result.getByDisplayValue(NEW_ADDRESS)).toBeInTheDocument()
    expect(result.getByText(OLD_ADDRESS_STOPPED)).toBeInTheDocument()
    expect(result.getByText(REPLACE_STANDS)).toBeInTheDocument()
  })

  it('a closed sign-in prompt says nothing was replaced', async () => {
    stepUp.cancel = true
    renderSection()
    const box = await confirmReplace()

    expect(await box.findByRole('alert')).toHaveTextContent(`${STEP_UP_CANCELLED_MESSAGE} ${NOT_REPLACED}`)
    expect(client.replace).not.toHaveBeenCalled()
    expect(screen.queryByTestId('webhook-replace-result')).toBeNull()
    expect(screen.getByDisplayValue(ADDRESS)).toBeInTheDocument()
  })

  it('the hourly limit says when to try again, in minutes rounded up, and replaces nothing', async () => {
    client.replace.mockRejectedValue(limitedError('1441'))
    renderSection()
    const box = await confirmReplace()

    expect(await box.findByRole('alert')).toHaveTextContent(`${limitedLine(25)} ${NOT_REPLACED}`)
    expect(screen.queryByTestId('webhook-replace-result')).toBeNull()
    expect(screen.getByDisplayValue(ADDRESS)).toBeInTheDocument()
  })

  it('the hourly limit without a Retry-After says the server\'s sentence and that nothing was replaced', async () => {
    client.replace.mockRejectedValue(limitedError())
    renderSection()
    const box = await confirmReplace()

    expect(await box.findByRole('alert')).toHaveTextContent(`${LIMITED_SENTENCE} ${NOT_REPLACED}`)
  })
})

describe('Settings → Webhooks → Replace address: after', () => {
  it('reads the workspace again once the answer is closed, never while it is on the screen', async () => {
    client.replace.mockResolvedValue(REPLACED)
    renderSection()
    await confirmReplace()

    const result = await screen.findByTestId('webhook-replace-result')
    expect(workspaceState.refresh).not.toHaveBeenCalled()
    fireEvent.click(within(result).getByRole('button', { name: RESULT_DONE }))
    expect(workspaceState.refresh).toHaveBeenCalledOnce()
    expect(screen.queryByTestId('webhook-replace-result')).toBeNull()
    expect(screen.getByRole('button', { name: REPLACE_ACTION })).toBeEnabled()
    expect(client.preview).toHaveBeenCalledTimes(1)
  })

  it('keeps showing the answered address when the read after Done fails, until the read gives it back', async () => {
    client.replace.mockResolvedValue(REPLACED)
    const first = renderSection()
    await confirmReplace()
    fireEvent.click(within(await screen.findByTestId('webhook-replace-result')).getByRole('button', { name: RESULT_DONE }))

    // The page draws the section anew after that read; the provider kept its old value (the read failed).
    first.unmount()
    const again = renderSection()
    expect(screen.getByDisplayValue(NEW_ADDRESS)).toBeInTheDocument()
    expect(screen.queryByDisplayValue(ADDRESS)).toBeNull()

    workspaceState.current = { ...workspace('admin'), webhookUrl: NEW_ADDRESS }
    again.rerender(<WebhooksSection isOperator={false} readOnly={false} />)
    expect(screen.getByDisplayValue(NEW_ADDRESS)).toBeInTheDocument()

    // Once read back, the held address is forgotten: a later address from the read is the one shown.
    const LATER = 'https://api.example.test/api/webhooks/ws/a-later-key'
    workspaceState.current = { ...workspace('admin'), webhookUrl: LATER }
    again.rerender(<WebhooksSection isOperator={false} readOnly={false} />)
    expect(screen.getByDisplayValue(LATER)).toBeInTheDocument()
    expect(screen.queryByDisplayValue(NEW_ADDRESS)).toBeNull()
  })

  it('reads the workspace again when the section goes away with the answer open', async () => {
    client.replace.mockResolvedValue(REPLACED)
    const view = renderSection()
    await confirmReplace()
    await screen.findByTestId('webhook-replace-result')

    view.unmount()
    expect(workspaceState.refresh).toHaveBeenCalledOnce()
  })

  it('writes neither the address nor the key to the console', async () => {
    const methods = ['log', 'info', 'warn', 'error', 'debug'] as const
    const spies = methods.map((method) => vi.spyOn(console, method).mockImplementation(() => {}))
    client.replace.mockResolvedValue(REPLACED)
    renderSection()
    await confirmReplace()
    fireEvent.click(within(await screen.findByTestId('webhook-replace-result')).getByRole('button', { name: RESULT_DONE }))

    const written = spies.flatMap((spy) => spy.mock.calls.flat().map(String)).join(' ')
    spies.forEach((spy) => spy.mockRestore())
    expect(written).not.toContain(NEW_KEY)
  })
})
