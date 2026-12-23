// Theme voice — Studio on the host voice provider: Live, in the message box's "+" menu
// (components/chatbot/composer-menu.tsx), is checked while the tab's session is a live call, starts Live when chosen
// and ends it when chosen again, says why Live can't start, and is never fenced on the AI label; the room's wave
// (components/voice/host-presence-orb.tsx) shows while a session runs, in its phase, reading the engine's levels each
// frame.
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const voice = vi.hoisted(() => ({ current: null as unknown }))
const orb = vi.hoisted(() => ({ props: null as null | { state: string; levelsRef: { current: unknown }; horizon?: number } }))
vi.mock('@/components/voice/voice-provider', () => ({
  useHostVoice: () => voice.current,
  useOptionalHostVoice: () => voice.current,
}))
vi.mock('@/components/voice/PresenceOrb', () => ({
  PresenceOrb: (props: { state: string; levelsRef: { current: unknown }; horizon?: number }) => {
    orb.props = props
    return <div data-testid="orb" data-orb-state={props.state} />
  },
}))

import { ComposerMenu } from '@/components/chatbot/composer-menu'
import { MODES, type ChatModes } from '@/components/chatbot/composer-modes'
import { HostPresenceOrb } from '@/components/voice/host-presence-orb'
import { type HostVoiceStubPatch, hostVoiceStub } from '@/components/voice/__tests__/support/host-voice-stub'
import { PAGE_AI_LABEL, useAiLabelStore } from '@/lib/ai-label/store'
import { LIVE_REASON_SENTENCES } from '@/lib/voice/live/refusal'

const NO_OP = () => undefined
const MODES_OFF: ChatModes = {
  codeOn: false,
  planOn: false,
  missionOn: false,
  onCodeClick: NO_OP,
  onCodeOff: NO_OP,
  onPlanClick: NO_OP,
  onMissionClick: NO_OP,
  onMissionOff: NO_OP,
}

/** The menu's Live row, over a voice in this state, with the menu opened from the keyboard. */
async function liveRow(patch: HostVoiceStubPatch) {
  const stub = hostVoiceStub(patch)
  voice.current = stub
  render(<ComposerMenu onAttach={NO_OP} attachDisabled={false} modes={MODES_OFF} />)
  fireEvent.keyDown(screen.getByRole('button', { name: 'Attach files or choose a mode' }), { key: 'Enter' })
  const row = within(await screen.findByRole('menu')).getByRole('menuitemcheckbox', { name: 'Live' })
  return { stub, row }
}

function choose(item: HTMLElement): void {
  act(() => {
    fireEvent.click(item)
  })
}

afterEach(() => {
  cleanup()
  orb.props = null
  useAiLabelStore.getState().releaseLabel(PAGE_AI_LABEL)
})

describe("Live in the message box's menu", () => {
  it('starts Auto Live when chosen while no call runs', async () => {
    const { stub, row } = await liveRow({ snapshot: { mode: null, phase: 'idle' } })
    expect(row).toHaveAttribute('aria-checked', 'false')
    expect(row).toHaveAccessibleDescription(MODES.live.off)
    choose(row)
    expect(stub.start).toHaveBeenCalledWith({ mode: 'live' })
    expect(stub.stop).not.toHaveBeenCalled()
  })

  it('is checked during a live call, and choosing it ends the call', async () => {
    const { stub, row } = await liveRow({ snapshot: { mode: 'live', phase: 'speaking' } })
    expect(row).toHaveAttribute('aria-checked', 'true')
    expect(row).toHaveAccessibleDescription(MODES.live.on)
    choose(row)
    expect(stub.stop).toHaveBeenCalled()
    expect(stub.start).not.toHaveBeenCalled()
  })

  it("says why Live can't start, and still tries (the mint is the truth)", async () => {
    const reason = LIVE_REASON_SENTENCES.voice_live_plan_required
    const { stub, row } = await liveRow({ snapshot: { mode: null, phase: 'idle' }, available: { live: false, reason } })
    expect(row).toHaveAccessibleDescription(reason)
    expect(row).not.toHaveAttribute('aria-disabled')
    choose(row)
    expect(stub.start).toHaveBeenCalledWith({ mode: 'live' })
  })

  it('is never fenced on the AI label: hidden label, Live still works', async () => {
    useAiLabelStore.getState().setHidden(PAGE_AI_LABEL, true)
    const { stub, row } = await liveRow({ snapshot: { mode: null, phase: 'idle' } })
    expect(row).not.toHaveAttribute('aria-disabled')
    expect(row.closest('fieldset')).toBeNull()
    choose(row)
    expect(stub.start).toHaveBeenCalled()
  })
})

describe("Studio's presence wave", () => {
  it('shows while a session runs, in its phase, reading the levels each frame', () => {
    const stub = hostVoiceStub({ snapshot: { phase: 'speaking' }, levels: { user: 0.1, agent: 0.6 } })
    voice.current = stub
    render(<HostPresenceOrb horizon={0.74} />)
    expect(screen.getByTestId('orb').getAttribute('data-orb-state')).toBe('speaking')
    expect(orb.props?.horizon).toBe(0.74)
    expect(orb.props?.levelsRef.current).toEqual({ user: 0.1, agent: 0.6 })
    expect(orb.props?.levelsRef.current).toEqual({ user: 0.1, agent: 0.6 })
    expect(stub.readLevels).toHaveBeenCalledTimes(2)
  })

  it('draws nothing while no session runs', () => {
    voice.current = hostVoiceStub({ snapshot: { mode: null, phase: 'idle' } })
    render(<HostPresenceOrb />)
    expect(screen.queryByTestId('orb')).toBeNull()
  })
})
