/**
 * PRD-293 §4.5 — a switch row saves at once: the switch moves, the save is called with the new state, "Saved"
 * shows beside it for a moment. A refused save puts the switch back and says why: the server's sentence when it
 * answered one, a line of ours otherwise.
 */
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'

import { NOT_SAVED_FALLBACK } from '../parts-copy'
import { SwitchRow } from '../switch-row'
import { SAVED_SHOWN_MS } from '../use-instant-save'

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

function renderSwitch(onSave: (next: boolean) => Promise<void>) {
  return render(<SwitchRow label="Auto Live for this workspace" help="A microphone beside the message box." checked={false} onSave={onSave} />)
}

function theSwitch() {
  return screen.getByRole('switch', { name: 'Auto Live for this workspace' })
}

afterEach(() => {
  vi.useRealTimers()
  cleanup()
})

describe('a switch row', () => {
  it('carries the anchor a link to its setting names (PRD-315 1.11)', () => {
    render(<SwitchRow id="setting-voice.live" label="Live" checked={false} onSave={vi.fn()} testId="live-row" />)
    expect(document.getElementById('setting-voice.live')).toBe(screen.getByTestId('live-row'))
  })

  it('saves at once with the new state and says "Saved"', async () => {
    const onSave = vi.fn().mockResolvedValue(undefined)
    renderSwitch(onSave)
    expect(theSwitch()).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByText('Off')).toBeInTheDocument()
    fireEvent.click(theSwitch())
    expect(onSave).toHaveBeenCalledWith(true)
    expect(theSwitch()).toHaveAttribute('aria-checked', 'true')
    expect(await screen.findByRole('status')).toHaveTextContent('Saved')
    expect(screen.getByText('On')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('says "Saved" only for a moment', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    renderSwitch(vi.fn().mockResolvedValue(undefined))
    fireEvent.click(theSwitch())
    // No waitFor here: it waits on a timer of its own, and the clock is stopped.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(screen.getByRole('status')).toHaveTextContent('Saved')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(SAVED_SHOWN_MS)
    })
    expect(screen.queryByRole('status')).toBeNull()
    expect(theSwitch()).toHaveAttribute('aria-checked', 'true')
  })

  it('puts the switch back and shows the server sentence when the save is refused', async () => {
    const onSave = vi.fn().mockRejectedValue(refusal(409, 'Switched off for this install by the operator.'))
    renderSwitch(onSave)
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent('Switched off for this install by the operator.')
    await waitFor(() => expect(theSwitch()).toHaveAttribute('aria-checked', 'false'))
    expect(screen.queryByText('Saved')).toBeNull()
  })

  it('shows its own line when the failure carries no sentence meant for the person', async () => {
    renderSwitch(vi.fn().mockRejectedValue(refusal(502, 'Bad gateway from upstream')))
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent(NOT_SAVED_FALLBACK)
    expect(screen.queryByText('Bad gateway from upstream')).toBeNull()
  })

  it("says the section's own words when the failure carries no sentence meant for the person", async () => {
    render(
      <SwitchRow
        label="Auto Live for this workspace" checked={false} refusedWords="Auto Live was not changed."
        onSave={vi.fn().mockRejectedValue(refusal(502, 'Bad gateway from upstream'))}
      />,
    )
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent('Auto Live was not changed.')
    expect(screen.queryByText(NOT_SAVED_FALLBACK)).toBeNull()
  })

  it('says the sentence a section throws as its own refusal', async () => {
    renderSwitch(vi.fn().mockRejectedValue(new DraftRefusal('Open the app on this phone first.')))
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent('Open the app on this phone first.')
  })

  it("keeps the server's sentence on a coded refusal, even with a 5xx status", async () => {
    const coded = Object.assign(new Error('Service Unavailable'), {
      status: 503, body: { code: 'settings_unavailable', detail: 'Settings cannot be saved right now.' },
    })
    render(<SwitchRow label="Auto Live for this workspace" checked={false} refusedWords="Not changed." onSave={vi.fn().mockRejectedValue(coded)} />)
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent('Settings cannot be saved right now.')
  })

  it('does not show a 5xx detail that carries no code', async () => {
    const uncoded = Object.assign(new Error('Traceback in worker'), { status: 503, body: { detail: 'Traceback in worker' } })
    renderSwitch(vi.fn().mockRejectedValue(uncoded))
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent(NOT_SAVED_FALLBACK)
  })

  it('does not show a 4xx whose detail is a structure, not a sentence', async () => {
    const structured = Object.assign(new Error('{"code":"step_up"}'), { status: 403, body: { detail: { code: 'step_up' } } })
    render(<SwitchRow label="Auto Live for this workspace" checked={false} refusedWords="Not changed." onSave={vi.fn().mockRejectedValue(structured)} />)
    fireEvent.click(theSwitch())
    expect(await screen.findByRole('alert')).toHaveTextContent('Not changed.')
  })

  it('follows the saved state the section reads again', () => {
    const { rerender } = renderSwitch(vi.fn())
    rerender(<SwitchRow label="Auto Live for this workspace" checked onSave={vi.fn()} />)
    expect(theSwitch()).toHaveAttribute('aria-checked', 'true')
  })
})
