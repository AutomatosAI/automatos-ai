'use client'

import { useEffect, useId, useRef, useState, type ReactNode, type RefObject } from 'react'
import Link from 'next/link'

import { ErrorNote } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import type { PdlcChangeProof } from '@/lib/api/pdlc'
import type { PdlcChangeInWords, PdlcVerdict } from '@/lib/api/pdlc-words'
import type { ErrorText } from '@/lib/error-text'
import { dayAndTimeWords } from '@/lib/pdlc/day-words'
import { cn } from '@/lib/utils'
import { useCanActPdlc, useCanManagePdlc } from '../pdlc-change-proof-helpers'
import { cardWords, isApproval } from './card-words'
import { FRONT_BUTTON, FRONT_LINK, NewTabLink, SaidLine } from './front-parts'

const NOTE_MAX = 1000

export type ChangeAct = 'approve' | 'refuse' | 'send_back' | 'check_again' | 'look_again'

export interface ChangeActsState {
  readonly busy: ChangeAct | null
  readonly error: ErrorText | null
  /** What this person added to a send-back that someone else had made already: it is not on GitHub. */
  readonly unsentNote: string | null
  readonly approve: (notAnAuthor: boolean) => void
  readonly refuse: (reason: string) => void
  readonly sendBack: (note: string) => void
  readonly checkAgain: () => void
  /** Reads the change again, when only GitHub did not answer. */
  readonly lookAgain: () => void
}

export interface ChangeActionsProps {
  readonly words: PdlcChangeInWords
  readonly proof: PdlcChangeProof
  readonly acts: ChangeActsState
  /** False when checks are switched off on this installation: then none can start. */
  readonly checksOn: boolean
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
      <p>Sending it back writes a comment on GitHub, with what we found, for {to ?? 'the person who made it'} to read.</p>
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

const UNSAFE: ReadonlySet<PdlcVerdict> = new Set(['not_yet', 'could_not_check'])

/** Why the button someone looks for isn't here, in the server's words. One reason: with an unsafe change, sending it back. */
function whyNoButton({ verdict, approve, send_back: sendBack, check_again: again }: PdlcChangeInWords): string | null {
  if (sendBack.may || sendBack.sent_at) return null
  if (UNSAFE.has(verdict)) return sendBack.why_not ?? (approve.may ? null : approve.why_not ?? again.why_not)
  return approve.may ? null : approve.why_not ?? sendBack.why_not ?? again.why_not
}

function SentBack({ words, unsentNote }: { readonly words: PdlcChangeInWords; readonly unsentNote: string | null }) {
  const { to, sent_at: sentAt, sent_by: by } = words.send_back
  const when = dayAndTimeWords(sentAt)
  return (
    <>
      {when && <p>Sent back to {to ?? 'the person who made it'}{by && ` by ${by}`} {when}.</p>}
      <SaidLine>
        {when && unsentNote && `${by ?? 'Someone else'} sent it back first, so your note was not added. You can copy it from here.`}
      </SaidLine>
      {when && unsentNote && <Textarea aria-label="Your note" readOnly rows={2} value={unsentNote} />}
    </>
  )
}

type MainButton = 'approve' | 'send_back' | 'check_again' | 'look_again' | 'settings' | 'on_github' | null

interface Offered {
  readonly approve: boolean
  readonly sendBack: boolean
  readonly check: boolean
  readonly lookAgain: boolean
  /** The app's settings, for who may put right there what kept us from knowing. */
  readonly settings: string | null
  /** The one loud button. Null: nothing here is the next step. */
  readonly main: MainButton
}

/**
 * Approve is loud only when the change is safe. When we could not check it, that is not the fault of whoever made it, so
 * the next step is a new check, not sending it back; or the app's settings, when a new check would only say the same again;
 * or another look, when only GitHub was silent. Once it is approved, somebody merges it on GitHub. Once it is sent back the next step is theirs, and a change that is
 * safe or done needs no new check, so that button stays quiet.
 */
function offered({ words, proof, checksOn }: ChangeActionsProps, mayOpenSettings: boolean): Offered {
  const { approve: card, send_back: back } = words
  const approve = card.may && card.card_id !== null && card.answer !== null
  const sendBack = back.may
  const check = checksOn && words.check_again.may && proof.pr_url !== null
  const settings = mayOpenSettings && words.settings ? words.settings.href : null
  const lookAgain = Boolean(words.look_again)
  const pick = (): MainButton => {
    if (words.on_github?.is_next) return 'on_github'
    if (words.settings) return settings ? 'settings' : null
    if (lookAgain) return 'look_again'
    if (approve && (words.verdict === 'safe' || !isApproval(proof))) return 'approve'
    if (sendBack && !(check && words.verdict === 'could_not_check')) return 'send_back'
    const isSettled = words.verdict === 'safe' || words.verdict === 'finished'
    return check && !back.sent_at && !isSettled ? 'check_again' : null
  }
  return { approve, sendBack, check, lookAgain, settings, main: pick() }
}

interface BarProps extends Omit<ChangeActionsProps, 'checksOn'> {
  readonly offer: Offered
  readonly note: string
  readonly refusing: boolean
  readonly noButton: RefObject<HTMLButtonElement>
  readonly onApprove: () => void
  readonly onRefuse: () => void
}

/** The buttons, the loud one first, and under them what went wrong when one was pressed: on a phone nothing else is in sight. */
function Buttons({ words, proof, acts, offer, note, refusing, noButton, onApprove, onRefuse }: BarProps) {
  const ask = cardWords(proof)
  const { main } = offer
  const to = words.send_back.to
  const button = (which: ChangeAct, label: string, whileBusy: string, onClick: () => void) => (
    <Button
      key={which}
      type="button"
      ref={which === 'refuse' ? noButton : undefined}
      variant={main === which ? 'default' : 'outline'}
      className={main === which ? LOUD_BUTTON : BAR_BUTTON}
      disabled={acts.busy !== null}
      onClick={onClick}
    >
      {acts.busy === which ? whileBusy : label}
    </Button>
  )
  const link = (which: 'settings' | 'on_github', label: string, href: string) => (
    <Button key={which} asChild variant={main === which ? 'default' : 'outline'} className={main === which ? LOUD_BUTTON : BAR_BUTTON}>
      {which === 'settings' ? <Link href={href as never}>{label}</Link> : <NewTabLink href={href}>{label}</NewTabLink>}
    </Button>
  )
  const mayRefuse = offer.approve && !refusing && (main === 'approve' || !offer.sendBack)
  const buttons = [
    main === 'on_github' && words.on_github && link('on_github', words.on_github.label, words.on_github.href),
    offer.settings && words.settings && link('settings', words.settings.label, offer.settings),
    offer.lookAgain && button('look_again', 'Try again', 'Asking GitHub…', acts.lookAgain),
    offer.sendBack && main !== 'approve' && button('send_back', `Send back${to ? ` to ${to}` : ''}`, 'Sending…', () => acts.sendBack(note)),
    offer.approve && button('approve', ask.yes, 'Saving…', onApprove),
    mayRefuse && button('refuse', ask.no, 'Saving…', onRefuse),
    offer.check && main !== 'approve' && button('check_again', 'Check again', 'Starting…', acts.checkAgain),
  ].filter((one): one is JSX.Element => Boolean(one))
  return (
    <ButtonBar>
      {[...buttons.filter((one) => one.key === main), ...buttons.filter((one) => one.key !== main)]}
      <ErrorNote error={acts.error} className="basis-full text-sm" />
    </ButtonBar>
  )
}

/** "Don't approve" opens a form in its place. "Go back" gives the keyboard back to it. */
function useRefusing() {
  const [refusing, setRefusing] = useState(false)
  const noButton = useRef<HTMLButtonElement>(null)
  const wentBack = useRef(false)
  useEffect(() => {
    if (!refusing && wentBack.current) noButton.current?.focus()
    wentBack.current = false
  }, [refusing])
  const cancel = () => {
    wentBack.current = true
    setRefusing(false)
  }
  return { refusing, noButton, refuse: () => setRefusing(true), cancel }
}

/** The result's buttons: one is loud. A person who may do nothing here sees why, and no button. */
export function ChangeActions(props: ChangeActionsProps) {
  const { words, proof, acts } = props
  const [note, setNote] = useState('')
  const [notMine, setNotMine] = useState(false)
  const [askedToTick, setAskedToTick] = useState(false)
  const { refusing, noButton, refuse, cancel } = useRefusing()
  const { approve } = words
  const canAct = useCanActPdlc()
  const canManage = useCanManagePdlc()
  const offer = offered(props, words.settings?.who === 'editor' ? canAct : canManage)
  const approveIsMain = offer.main === 'approve'
  const none = whyNoButton(words)

  const onApprove = () => {
    if (approve.confirm_not_author && !notMine) setAskedToTick(true)
    else acts.approve(notMine)
  }

  return (
    <div className="flex flex-col gap-4">
      {offer.approve && approve.does && <p>{approve.does}</p>}
      {offer.approve && approve.confirm_not_author && (
        <NotMine
          names={unknownAuthors(proof, approve.card_id)}
          checked={notMine}
          missing={askedToTick && !notMine}
          onChange={(next) => { setNotMine(next); setAskedToTick(false) }}
        />
      )}
      {(offer.approve || offer.sendBack || offer.check || offer.lookAgain || offer.main !== null)
        ? <Buttons words={words} proof={proof} acts={acts} offer={offer} note={note} refusing={refusing} noButton={noButton} onApprove={onApprove} onRefuse={refuse} />
        : <ErrorNote error={acts.error} className="text-sm" />}
      {offer.check && approveIsMain && (
        <button type="button" disabled={acts.busy !== null} onClick={acts.checkAgain} className={cn(FRONT_LINK, 'min-h-8 self-start text-sm')}>
          {acts.busy === 'check_again' ? 'Starting…' : 'Check again first'}
        </button>
      )}
      {refusing && approve.card_id !== null && <RefuseForm sureNo={cardWords(proof).sureNo} busy={acts.busy === 'refuse'} onRefuse={acts.refuse} onCancel={cancel} />}
      {offer.sendBack && !approveIsMain && <SendBackNote words={words} note={note} onNote={setNote} />}
      <SentBack words={words} unsentNote={acts.unsentNote} />
      {none && <p className="text-muted-foreground">{none}</p>}
    </div>
  )
}
