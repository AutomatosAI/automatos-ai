'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'

import { answerPdlcCard, getPdlcChange, startProvePr, type PdlcChangeProof } from '@/lib/api/pdlc'
import { sendBackPdlcChange, type PdlcChangeInWords } from '@/lib/api/pdlc-words'
import { errorText, type ErrorText } from '@/lib/error-text'
import { pdlcChangeHref } from '@/lib/pdlc/old-links'
import { cardWords } from './card-words'
import type { ChangeAct, ChangeActsState } from './change-actions'
import { useAskAgain } from './use-loaded'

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
}

interface ChangeRead {
  readonly proof: PdlcChangeProof | null
  readonly setProof: (proof: PdlcChangeProof) => void
  readonly loading: boolean
  readonly loadError: ErrorText | null
  /** Null when it failed, or when a newer read took its place. */
  readonly read: (justWaiting?: boolean) => Promise<PdlcChangeProof | null>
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

  return { proof, setProof, loading, loadError, read }
}

/** One change: read, read again while a check runs, and answered. The page is drawn anew for another change. */
export function useChange(runId: string, pollMs?: number): ChangeState {
  const router = useRouter()
  const { proof, setProof, loading, loadError, read } = useChangeRead(runId)
  const [busy, setBusy] = useState<ChangeAct | null>(null)
  const [actError, setActError] = useState<ErrorText | null>(null)
  const [decision, setDecision] = useState<ChangeDecision | null>(null)

  const reload = useCallback(() => read(), [read])
  const lookAgain = useCallback(async () => {
    await read(true)
  }, [read])
  useAskAgain(proof?.in_words?.verdict === 'checking' && busy === null, lookAgain, pollMs)

  const act = async (kind: ChangeAct, work: (current: PdlcChangeProof) => Promise<void>) => {
    if (!proof || busy) return
    setBusy(kind)
    setActError(null)
    try {
      await work(proof)
    } catch (err) {
      setActError(errorText(err, FAILED[kind]))
    } finally {
      setBusy(null)
    }
  }

  const answer = (kind: 'approve' | 'refuse', body: { reason?: string; not_an_author?: boolean }) =>
    act(kind, async (current) => {
      const { card_id: cardId = null, answer: yes = null } = current.in_words?.approve ?? {}
      if (cardId === null || yes === null) return
      const { saidYes, saidNo } = cardWords(current)
      await answerPdlcCard(runId, cardId, { answer: kind === 'approve' ? yes : 'no', ...body })
      const fresh = await read()
      setDecision({ saidYes: kind === 'approve', title: kind === 'approve' ? saidYes : saidNo, words: fresh?.in_words ?? null })
    })

  const acts: ChangeActsState = {
    busy,
    error: actError,
    approve: (notAnAuthor) => void answer('approve', notAnAuthor ? { not_an_author: true } : {}),
    refuse: (reason) => void answer('refuse', reason.trim() ? { reason: reason.trim() } : {}),
    sendBack: (note) => void act('send_back', async () => {
      setProof(await sendBackPdlcChange(runId, note.trim() || null))
    }),
    checkAgain: () => void act('check_again', async (current) => {
      if (!current.pr_url) return
      const next = await startProvePr({ pr_url: current.pr_url, app_id: current.app?.id })
      router.push(pdlcChangeHref(next.run_id) as never)
    }),
  }

  return { proof, loading, loadError, reload, acts, decision, closeDecision: () => setDecision(null) }
}
