/**
 * PRD-315 5.2, 5.3 — the message box shows four controls before anything is opened ("+", the agent, voice, Send). The
 * "+" menu attaches files and holds the modes, each with a line saying what it does; a mode that is on shows as a chip
 * above the box that turns it off. Everything in the menu is reached from the keyboard.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const voice = vi.hoisted(() => ({ current: null as unknown }))
vi.mock('@/components/voice/voice-provider', () => ({ useOptionalHostVoice: () => voice.current }))
vi.mock('@/lib/api-client', () => ({ apiClient: { uploadAttachment: vi.fn() } }))
vi.mock('../agent-selector', () => ({ AgentSelector: () => <button type="button">Select agent</button> }))

import { type HostVoiceStubPatch, hostVoiceStub } from '@/components/voice/__tests__/support/host-voice-stub'
import { VOICE_BUTTON_WORDS } from '@/components/voice/voice-button-view'
import { MODES, type ChatModes } from '../composer-modes'
import { MultimodalInput } from '../multimodal-input'

const MENU = 'Attach files or choose a mode'
const IDLE: HostVoiceStubPatch = { snapshot: { mode: null, phase: 'idle', micOpen: false, chatId: null } }

function chatModes(patch: Partial<ChatModes> = {}): ChatModes {
  return {
    codeOn: false,
    planOn: false,
    missionOn: false,
    onCodeClick: vi.fn(),
    onCodeOff: vi.fn(),
    onPlanClick: vi.fn(),
    onMissionClick: vi.fn(),
    onMissionOff: vi.fn(),
    ...patch,
  }
}

function draw({ modes = chatModes(), status = 'ready' }: { modes?: ChatModes; status?: string } = {}) {
  voice.current = hostVoiceStub(IDLE)
  const view = render(
    <MultimodalInput
      chatId="chat-1"
      status={status}
      stop={vi.fn()}
      sendMessage={vi.fn()}
      selectedVisibilityType="private"
      onAgentChange={vi.fn()}
      modes={modes}
    />,
  )
  const picker = view.container.querySelector<HTMLInputElement>('input[type="file"]')
  if (!picker) throw new Error('no file picker drawn')
  return { modes, picker }
}

/** Opens the "+" menu from the keyboard. */
async function openMenu(): Promise<HTMLElement> {
  fireEvent.keyDown(screen.getByRole('button', { name: MENU }), { key: 'Enter' })
  return screen.findByRole('menu')
}

function choose(item: HTMLElement): void {
  act(() => {
    fireEvent.click(item)
  })
}

afterEach(() => {
  cleanup()
  voice.current = null
})

describe('the message box before anything is opened', () => {
  it('shows four controls: the plus menu, the agent, voice and Send', () => {
    draw()
    const names = screen.getAllByRole('button').map((button) => button.getAttribute('aria-label') ?? button.textContent)
    expect(names).toEqual([MENU, 'Select agent', VOICE_BUTTON_WORDS.hold, 'Send message'])
  })

  it('shows Stop in the place of Send while Auto answers', () => {
    draw({ status: 'streaming' })
    expect(screen.getAllByRole('button')).toHaveLength(4)
    expect(screen.getByRole('button', { name: 'Stop generating' })).toBeInTheDocument()
  })
})

describe('the plus menu', () => {
  it('lists Attach files and the four modes, each saying what it does', async () => {
    draw()
    const menu = await openMenu()
    expect(within(menu).getByRole('menuitem', { name: 'Attach files' })).toBeInTheDocument()
    expect(within(menu).getByRole('menuitemcheckbox', { name: 'Live' })).toHaveAccessibleDescription(MODES.live.off)
    expect(within(menu).getByRole('menuitem', { name: 'Code' })).toHaveAccessibleDescription(MODES.code.off)
    expect(within(menu).getByRole('menuitemcheckbox', { name: 'Plan' })).toHaveAccessibleDescription(MODES.plan.off)
    expect(within(menu).getByRole('menuitem', { name: 'Mission' })).toHaveAccessibleDescription(MODES.mission.off)
  })

  it('opens the file picker', async () => {
    const { picker } = draw()
    const opened = vi.spyOn(picker, 'click').mockImplementation(() => undefined)
    choose(within(await openMenu()).getByRole('menuitem', { name: 'Attach files' }))
    expect(opened).toHaveBeenCalledOnce()
  })

  it.each([
    ['menuitem', 'Code', 'onCodeClick'],
    ['menuitemcheckbox', 'Plan', 'onPlanClick'],
    ['menuitem', 'Mission', 'onMissionClick'],
  ] as const)('chooses the %s %s', async (role, name, handler) => {
    const { modes } = draw()
    choose(within(await openMenu()).getByRole(role, { name }))
    expect(modes[handler]).toHaveBeenCalledOnce()
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
  })

  it('holds attaching back while a reply streams, and leaves the modes free', async () => {
    draw({ status: 'streaming' })
    const menu = await openMenu()
    expect(within(menu).getByRole('menuitem', { name: 'Attach files' })).toHaveAttribute('aria-disabled', 'true')
    expect(within(menu).getByRole('menuitemcheckbox', { name: 'Plan' })).not.toHaveAttribute('aria-disabled')
  })

  it('says a mode is on, and what choosing it does then', async () => {
    draw({ modes: chatModes({ planOn: true }) })
    const plan = within(await openMenu()).getByRole('menuitemcheckbox', { name: 'Plan' })
    expect(plan).toHaveAttribute('aria-checked', 'true')
    expect(plan).toHaveAccessibleDescription(MODES.plan.on)
  })
})

describe('the chips of the modes that are on', () => {
  it('shows none while no mode is on', () => {
    draw()
    expect(screen.queryByTestId(/^mode-chip-/)).toBeNull()
  })

  it('turns Plan off and gives the box the focus back', () => {
    const { modes } = draw({ modes: chatModes({ planOn: true }) })
    fireEvent.click(screen.getByRole('button', { name: 'Plan is on, turn it off' }))
    expect(modes.onPlanClick).toHaveBeenCalledOnce()
    expect(screen.getByRole('textbox')).toHaveFocus()
  })

  it('closes Code, and shows a chip for each mode that is on', () => {
    const { modes } = draw({ modes: chatModes({ codeOn: true, missionOn: true }) })
    fireEvent.click(screen.getByTestId('mode-chip-code'))
    fireEvent.click(screen.getByTestId('mode-chip-mission'))
    expect(modes.onCodeOff).toHaveBeenCalledOnce()
    expect(modes.onMissionOff).toHaveBeenCalledOnce()
    expect(modes.onCodeClick).not.toHaveBeenCalled()
  })
})
