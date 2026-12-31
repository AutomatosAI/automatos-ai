/**
 * A sentence someone typed on another page and wants to ask Auto, waiting for the chat box. It is held in this page's
 * memory only: never in an address, never stored. The box shows it, and the person presses Send.
 */
import { useEffect, useRef } from 'react'

let waiting: string | null = null

/** Leave `text` for the next chat box. */
export function leaveWordsForAuto(text: string): void {
  waiting = text.trim() || null
}

/** Puts words left for Auto in this chat box. A box that goes away with them still unsent leaves them for the next. */
export function useWordsForAuto(text: string, setText: (text: string) => void): void {
  const latest = useRef(text)
  latest.current = text
  const setLatest = useRef(setText)
  setLatest.current = setText
  useEffect(() => {
    const words = waiting
    if (words === null || (latest.current && latest.current !== words)) return undefined
    waiting = null
    latest.current = words
    setLatest.current(words)
    return () => {
      if (latest.current === words && waiting === null) waiting = words
    }
  }, [])
}
