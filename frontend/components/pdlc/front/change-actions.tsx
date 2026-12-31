'use client'

import { useEffect, useId, useRef, useState, type ReactNode } from 'react'

import { ErrorNote } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import type { PdlcChangeProof } from '@/lib/api/pdlc'
import type { PdlcChangeInWords } from '@/lib/api/pdlc-words'
import type { ErrorText } from '@/lib/error-text'
import { dayAndTimeWords } from '@/lib/pdlc/day-words'
import { cn } from '@/lib/utils'
import { cardWords } from './card-words'
import { FRONT_BUTTON, FRONT_LINK } from './front-parts'

const NOTE_MAX = 1000

export type ChangeAct = 'approve' | 'refuse' | 'send_back' | 'check_again'

export interface ChangeActsState {
  readonly busy: ChangeAct | null
  readonly error: ErrorText | null
  readonly approve: (notAnAuthor: boolean) => void
  readonly refuse: (reason: string) => void
  readonly sendBack: (note: string) => void
  readonly checkAgain: () => void
}

export interface ChangeActionsProps {
  readonly words: PdlcChangeInWords
  readonly proof: PdlcChangeProof
  readonly acts: ChangeActsState
}

/** The names nobody here has claimed as theirs, for the card this person is asked to answer. */
function unknownAuthors(proof: PdlcChangeProof, cardId: number | null): readonly string[] {
  return proof.approvals.pending.find((card) => card.card_id === cardId)?.unlinked_authors ?? []
}

/**
 * On a phone the buttons are a bar at the foot of the screen, so they are there however far down someone has read.
 * It ends beside the floating Ask Auto button, not under it. From a tablet up they stand under the result.
 */
function ButtonBar({ children }: { readonly children: ReactNode }) {
  return (
    <div
      data-testid="change-buttons"
      className="fixed inset-x-0 bottom-0 z-30 flex flex-col gap-2.5 border-t border-border bg-background px-4 pb-4 pr-[4.5rem] pt-3 sm:static sm:z-auto sm:flex-row sm:flex-wrap sm:gap-3 sm:border-0 sm:bg-transparent sm:p-0"
    >
      {children}
    </div>
  )
}

const BAR_BUTTON = cn(FRONT_BUTTON, 'w-full sm:w-auto')
const LOUD_BUTTON = cn(BAR_BUTTON, 'max-sm:min-h-[52px] max-sm:text-base')

function NotMine({ names, checked, missing, onChange }: { readonly names: readonly string[]; readonly checked: boolean; readonly missing: boolean; readonly onChange: (next: boolean) => void }) {
  const id = useId()
  const box = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (missing) box.current?.focus()
  }, [missing])
  return (
    <div className="flex flex-col gap-1">
      <label className="flex min-h-[44px] items-center gap-3">
        <input
          ref={box}
          type="checkbox"
          className="h-5 w-5 shrink-0"
          checked={checked}
          aria-invalid={missing || undefined}
          aria-describedby={missing ? id : undefined}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span className="min-w-0">
          I didn&apos;t write this change
          {names.length > 0 && <span className="text-muted-foreground"> (it was made by {names.join(', ')} on GitHub)</span>}
        </span>
      </label>
      {missing && <p id={id} role="alert" className="text-sm text-destructive">Tick this first: someone else has to approve what you wrote.</p>}
    </div>
  )
}

function RefuseForm({ busy, sureNo, onRefuse, onCancel }: { readonly busy: boolean; readonly sureNo: string; readonly onRefuse: (reason: string) => void; readonly onCancel: () => void }) {
  const [reason, setReason] = useState('')
  const field = useRef<HTMLTextAreaElement>(null)
  useEffect(() => field.current?.focus(), [])
  return (
    <form
      className="flex flex-col gap-3 border-t border-border pt-4"
      onSubmit={(event) => { event.preventDefault(); onRefuse(reason) }}
    >
      <label htmlFor="pdlc-refuse-reason" className="font-medium">Why not? You can leave this empty.</label>
      <Textarea ref={field} id="pdlc-refuse-reason" rows={2} maxLength={NOTE_MAX} value={reason} onChange={(event) => setReason(event.target.value)} />
      <div className="flex flex-wrap gap-3">
        <Button type="submit" variant="outline" disabled={busy} className={FRONT_BUTTON}>{busy ? 'Saving…' : sureNo}</Button>
        <Button type="button" variant="ghost" disabled={busy} className={FRONT_BUTTON} onClick={onCancel}>Go back</Button>
      </div>
    </form>
  )
}

/** What pressing "Send back" writes, to read first, and a place to add to it. Closed: it asks nothing of anyone. */
function SendBackNote({ words, note, onNote }: { readonly words: PdlcChangeInWords; readonly note: string; readonly onNote: (next: string) => void }) {
  const to = words.send_back.to
  return (
    <div className="flex flex-col gap-1 text-sm">
      <p>Sending it back writes a comment on GitHub, with what failed, for {to ?? 'the person who made it'} to read.</p>
      <details>
        <summary className={cn('inline-block cursor-pointer py-1', FRONT_LINK)}>Read the comment, or add to it</summary>
        <div className="mt-2 flex flex-col gap-3">
          <p data-testid="send-back-preview" className="whitespace-pre-wrap break-words rounded-lg border border-border bg-background px-4 py-3">
            {words.send_back.preview}
          </p>
          <label htmlFor="pdlc-send-back-note" className="font-medium">Add a note. You can leave this empty.</label>
          <Textarea id="pdlc-send-back-note" rows={2} maxLength={NOTE_MAX} value={note} onChange={(event) => onNote(event.target.value)} />
        </div>
      </details>
    </div>
  )
}

/** Why there is no button here, in the server's words. One reason: the one about the button someone looks for. */
function whyNoButton(words: PdlcChangeInWords): string | null {
  if (words.approve.may || words.send_back.may || words.send_back.sent_at) return null
  return words.approve.why_not ?? words.send_back.why_not ?? words.check_again.why_not
}

function SentBack({ words }: { readonly words: PdlcChangeInWords }) {
  const when = dayAndTimeWords(words.send_back.sent_at)
  if (!when) return null
  return <p>Sent back to {words.send_back.to ?? 'the person who made it'} {when}.</p>
}

/** The result's buttons: one is loud. A person who may do nothing here sees why, and no button. */
export function ChangeActions({ words, proof, acts }: ChangeActionsProps) {
  const [note, setNote] = useState('')
  const [notMine, setNotMine] = useState(false)
  const [askedToTick, setAskedToTick] = useState(false)
  const [refusing, setRefusing] = useState(false)
  const { approve, send_back: sendBack } = words
  const mayApprove = approve.may && approve.card_id !== null && approve.answer !== null
  const ask = cardWords(proof)
  const mayCheck = words.check_again.may && proof.pr_url !== null
  const approveIsLoud = mayApprove && (words.verdict === 'safe' || !sendBack.may)
  const hasButtons = mayApprove || sendBack.may || mayCheck
  const busy = acts.busy !== null
  const none = whyNoButton(words)

  const onApprove = () => {
    if (approve.confirm_not_author && !notMine) {
      setAskedToTick(true)
      return
    }
    acts.approve(notMine)
  }

  return (
    <div className="flex flex-col gap-4">
      {mayApprove && approve.does && <p>{approve.does}</p>}
      {mayApprove && approve.confirm_not_author && (
        <NotMine
          names={unknownAuthors(proof, approve.card_id)}
          checked={notMine}
          missing={askedToTick && !notMine}
          onChange={(next) => { setNotMine(next); setAskedToTick(false) }}
        />
      )}
      {hasButtons && (
        <ButtonBar>
          {sendBack.may && !approveIsLoud && (
            <Button type="button" className={LOUD_BUTTON} disabled={busy} onClick={() => acts.sendBack(note)}>
              {acts.busy === 'send_back' ? 'Sending…' : `Send back${sendBack.to ? ` to ${sendBack.to}` : ''}`}
            </Button>
          )}
          {mayApprove && (
            <Button type="button" variant={approveIsLoud ? 'default' : 'outline'} className={approveIsLoud ? LOUD_BUTTON : BAR_BUTTON} disabled={busy} onClick={onApprove}>
              {acts.busy === 'approve' ? 'Saving…' : ask.yes}
            </Button>
          )}
          {mayApprove && !refusing && (approveIsLoud || !sendBack.may) && (
            <Button type="button" variant="outline" className={BAR_BUTTON} disabled={busy} onClick={() => setRefusing(true)}>{ask.no}</Button>
          )}
          {mayCheck && !approveIsLoud && (
            <Button type="button" variant={mayApprove || sendBack.may ? 'outline' : 'default'} className={BAR_BUTTON} disabled={busy} onClick={acts.checkAgain}>
              {acts.busy === 'check_again' ? 'Starting…' : 'Check again'}
            </Button>
          )}
        </ButtonBar>
      )}
      <ErrorNote error={acts.error} className="text-sm" />
      {mayCheck && approveIsLoud && (
        <button type="button" disabled={busy} onClick={acts.checkAgain} className={cn(FRONT_LINK, 'min-h-8 self-start text-sm')}>
          {acts.busy === 'check_again' ? 'Starting…' : 'Check it again first'}
        </button>
      )}
      {refusing && mayApprove && <RefuseForm sureNo={ask.sureNo} busy={acts.busy === 'refuse'} onRefuse={acts.refuse} onCancel={() => setRefusing(false)} />}
      {sendBack.may && !approveIsLoud && <SendBackNote words={words} note={note} onNote={setNote} />}
      <SentBack words={words} />
      {none && <p className="text-muted-foreground">{none}</p>}
    </div>
  )
}
