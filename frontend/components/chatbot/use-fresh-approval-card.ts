'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

import type { ErrorNoteText } from '@/components/shared'
import { getPdlcBlueprint, type BlueprintApprovalCardPayload } from '@/lib/api/pdlc-blueprints'
import { errorText, reloadErrorText } from '@/lib/error-text'

export interface FreshApprovalCard {
  /** The newest there is. Null only while a card that was given nothing loads. */
  readonly card: BlueprintApprovalCardPayload | null
  /** True once the server was asked since the card was drawn. Until then nobody may say yes to what it shows. */
  readonly isFresh: boolean
  readonly checking: boolean
  readonly loadError: ErrorNoteText | null
  readonly checkAgain: () => Promise<void>
  readonly replace: (card: BlueprintApprovalCardPayload) => void
}

/** A card in a chat stays as it was on the day it was sent, so a drawn card asks the server first. One that is on needs no asking. */
export function useFreshApprovalCard(blueprintId: string, given: BlueprintApprovalCardPayload | null): FreshApprovalCard {
  const [fresh, setFresh] = useState<BlueprintApprovalCardPayload | null>(null)
  const [checking, setChecking] = useState(false)
  const [loadError, setLoadError] = useState<ErrorNoteText | null>(null)
  const asked = useRef(0)
  const isOn = given?.status.toLowerCase() === 'active'
  const hasSomething = useRef(false)
  hasSomething.current = Boolean(fresh ?? given)

  const checkAgain = useCallback(async () => {
    const mine = ++asked.current
    setChecking(true)
    try {
      const answer = await getPdlcBlueprint(blueprintId)
      if (mine !== asked.current) return
      setFresh(answer.approval_card)
      setLoadError(null)
    } catch (err) {
      if (mine !== asked.current) return
      setLoadError(hasSomething.current ? reloadErrorText(err) : errorText(err, 'Could not load this approval.'))
    } finally {
      if (mine === asked.current) setChecking(false)
    }
  }, [blueprintId])

  const replace = useCallback((card: BlueprintApprovalCardPayload) => {
    asked.current += 1 // an answer that is still on its way is older than this one
    setFresh(card)
    setChecking(false)
    setLoadError(null)
  }, [])

  useEffect(() => {
    if (!isOn) void checkAgain()
    return () => { asked.current += 1 }
  }, [isOn, checkAgain])

  return { card: fresh ?? given, isFresh: fresh !== null, checking, loadError, checkAgain, replace }
}
