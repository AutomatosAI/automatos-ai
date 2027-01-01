'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'

import { answerPdlcCard, getPdlcChange, startProvePr, type PdlcChangeProof } from '@/lib/api/pdlc'
import { sendBackPdlcChange, type PdlcChangeInWords } from '@/lib/api/pdlc-words'
import { errorText, type ErrorText } from '@/lib/error-text'
import { pdlcChangeHref } from '@/lib/pdlc/old-links'
import { cardWords, yesTitle } from './card-words'
import type { ChangeAct, ChangeActsState } from './change-actions'
import { useAskAgain, useAskOnReturn } from './use-loaded'

/** What this person just decided, and what the server says about the change since. */
export interface ChangeDecision {
  readonly saidYes: boolean
  /** What they did, as the page's title: "Approved", "Plan agreed". */
  readonly title: string
  /** Null when the change could not be read again: then nothing is said about what comes next. */
  readonly words: PdlcChangeInWords | null
}

export interface ChangeState {
  readonly proof: PdlcChangeProof | null
  readonly loading: boolean
  readonly loadError: ErrorText | null
  readonly reload: () => Promise<PdlcChangeProof | null>
  readonly acts: ChangeActsState
  readonly decision: ChangeDecision | null
  readonly closeDecision: () => void
}

const FAILED: Readonly<Record<ChangeAct, string>> = {
  approve: 'Your approval was not saved.',
  refuse: 'Your answer was not saved.',
  send_back: 'It was not sent back.',
  check_again: 'The new check did not start.',
  look_again: 'We could not look again.',
}

/** Another look that brought nothing new has to say so, or the button seems to do nothing. */
const STILL_SILENT: ErrorText = { message: 'GitHub still has not answered. Try again in a few minutes.' }

interface ChangeRead {
  readonly proof: PdlcChangeProof | null
  /** Shows what an answer brought. A read that was on its way is older, so it is dropped. */
  readonly show: (next: PdlcChangeProof) => void
  readonly loading: boolean
  readonly loadError: ErrorText | null
  /** Null when it failed, or when a newer read took its place. */
  readonly read: (justWaiting?: boolean) => Promise<PdlcChangeProof | null>
  /** Asks GitHub once more. Null when something newer was asked or shown meanwhile. It throws, so that its button can say so. */
  readonly lookAgain: () => Promise<PdlcChangeProof | null>
}

/**
 * Only an answer that asked GitHub knows whether there is a newer version since. While a check runs that isn't asked
 * each time; the moment it ends it is, so "safe" is never said about a version that has been replaced.
 */
async function ask(runId: string, justWaiting: boolean): Promise<PdlcChangeProof> {
  if (justWaiting) {
    const quick = await getPdlcChange(runId, false)
    if (quick.in_words?.verdict === 'checking') return quick
  }
  return getPdlcChange(runId, true)
}

/** Reads one change. A late answer to an older question is dropped. */
function useChangeRead(runId: string): ChangeRead {
  const [proof, setProof] = useState<PdlcChangeProof | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<ErrorText | null>(null)
  const generation = useRef(0)

  const read = useCallback(async (justWaiting = false): Promise<PdlcChangeProof | null> => {
    const mine = ++generation.current
    setLoading(true)
    setLoadError(null)
    try {
      const next = await ask(runId, justWaiting)
      if (mine !== generation.current) return null
      setProof(next)
      return next
    } catch (err) {
      if (mine === generation.current) setLoadError(errorText(err, 'Could not load this change.'))
      return null
    } finally {
      if (mine === generation.current) setLoading(false)
    }
  }, [runId])

  useEffect(() => {
    setProof(null)
    void read()
    return () => {
      generation.current += 1
    }
  }, [read])

  const show = useCallback((next: PdlcChangeProof) => {
    generation.current += 1
    setProof(next)
    setLoading(false)
    setLoadError(null)
  }, [])

  const lookAgain = useCallback(async (): Promise<PdlcChangeProof | null> => {
    const mine = ++generation.current
    try {
      const next = await getPdlcChange(runId, true)
      if (mine !== generation.current) return null
      setProof(next)
      setLoadError(null)
      return next
    } finally {
      if (mine === generation.current) setLoading(false)
    }
  }, [runId])

  return { proof, show, loading, loadError, read, lookAgain }
}

interface Acting {
  readonly busy: ChangeAct | null
  readonly error: ErrorText | null
  readonly act: (kind: ChangeAct, work: (current: PdlcChangeProof) => Promise<void>) => Promise<void>
}

/** One thing at a time is done to a change, and what failed is kept to be said. */
function useActing(proof: PdlcChangeProof | null): Acting {
  const [busy, setBusy] = useState<ChangeAct | null>(null)
  const [error, setError] = useState<ErrorText | null>(null)
  const act: Acting['act'] = async (kind, work) => {
    if (!proof || busy) return
    setBusy(kind)
    setError(null)
    try {
      await work(proof)
    } catch (err) {
      setError(errorText(err, FAILED[kind]))
    } finally {
      setBusy(null)
    }
  }
  return { busy, error, act }
}

/** Asks again while a check runs, and when someone comes back to the page. Never in the middle of an answer. */
function useKeptFresh({ proof, read }: ChangeRead, busy: boolean, pollMs?: number): void {
  const lookAgain = useCallback(async () => {
    await read(true)
  }, [read])
  useAskAgain(proof?.in_words?.verdict === 'checking' && !busy, lookAgain, pollMs)
  useAskOnReturn(() => {
    if (proof && !busy) void read()
  })
}

/** One change: read, kept fresh, and answered. The page is drawn anew for another change. */
export function useChange(runId: string, pollMs?: number): ChangeState {
  const router = useRouter()
  const change = useChangeRead(runId)
  const { proof, show, loading, loadError, read, lookAgain } = change
  const { busy, error, act } = useActing(proof)
  const [decision, setDecision] = useState<ChangeDecision | null>(null)
  const [unsentNote, setUnsentNote] = useState<string | null>(null)
  const [askedInVain, setAskedInVain] = useState(false)
  useKeptFresh(change, busy !== null, pollMs)

  const answer = (kind: 'approve' | 'refuse', body: { reason?: string; not_an_author?: boolean }) =>
    act(kind, async (current) => {
      const { card_id: cardId = null, answer: yes = null } = current.in_words?.approve ?? {}
      if (cardId === null || yes === null) return
      const saidYes = kind === 'approve'
      await answerPdlcCard(runId, cardId, { answer: saidYes ? yes : 'no', ...body })
      const fresh = await read()
      setDecision({ saidYes, title: saidYes ? yesTitle(current, fresh) : cardWords(current).saidNo, words: fresh?.in_words ?? null })
    })

  const acts: ChangeActsState = {
    busy,
    error: error ?? (askedInVain && !busy && proof?.in_words?.look_again ? STILL_SILENT : null),
    unsentNote,
    approve: (notAnAuthor) => void answer('approve', notAnAuthor ? { not_an_author: true } : {}),
    refuse: (reason) => void answer('refuse', reason.trim() ? { reason: reason.trim() } : {}),
    sendBack: (typed) => void act('send_back', async () => {
      const note = typed.trim() || null
      const sent = await sendBackPdlcChange(runId, note)
      setUnsentNote(sent.note_added === false ? note : null)
      show(sent)
    }),
    checkAgain: () => void act('check_again', async (current) => {
      if (!current.pr_url) return
      const next = await startProvePr({ pr_url: current.pr_url, app_id: current.app?.id })
      router.push(pdlcChangeHref(next.run_id) as never)
    }),
    lookAgain: () => void act('look_again', async () => {
      setAskedInVain((await lookAgain()) !== null)
    }),
  }

  return { proof, loading, loadError, reload: read, acts, decision, closeDecision: () => setDecision(null) }
}
