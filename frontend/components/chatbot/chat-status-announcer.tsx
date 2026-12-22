'use client'

import { useEffect, useRef, useState } from 'react'

export const AUTO_THINKING_STATUS = 'Auto is thinking...'
export const AUTO_REPLY_COMPLETE_STATUS = 'Auto finished replying.'

interface ChatStatusAnnouncerProps {
  isBusy: boolean
}

/**
 * Persistent visually hidden live region that announces Auto's start and
 * completion transitions without speaking streaming token updates.
 */
export function ChatStatusAnnouncer({ isBusy }: ChatStatusAnnouncerProps) {
  const prevBusyRef = useRef(isBusy)
  const [statusMessage, setStatusMessage] = useState('')

  useEffect(() => {
    const wasBusy = prevBusyRef.current
    prevBusyRef.current = isBusy

    if (!wasBusy && isBusy) {
      setStatusMessage(AUTO_THINKING_STATUS)
    } else if (wasBusy && !isBusy) {
      setStatusMessage(AUTO_REPLY_COMPLETE_STATUS)
    }
  }, [isBusy])

  return (
    <div
      role="status"
      aria-live="polite"
      aria-atomic="true"
      className="sr-only"
    >
      {statusMessage}
    </div>
  )
}
