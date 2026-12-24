'use client'

/**
 * A bug report being written in Auto's floating panel. The launcher holds it (chat-widget.tsx), so the words, the
 * screenshot and a report on its way all stay when the panel is closed and opened again.
 */
import { useState, type ClipboardEvent, type FormEvent } from 'react'

import { useSubmitBugReport, type BugReportRequest, type BugReportResponse } from '@/hooks/use-bug-report-api'
import { useUser } from '@/lib/auth-hooks'

const MAX_SCREENSHOT_BYTES = 5 * 1024 * 1024

export interface BugReportFields {
  readonly title: string
  readonly description: string
  readonly severity: string
  readonly category: string
  readonly screenshot: string | null
}

type BugReportStage =
  | { readonly name: 'form' | 'loading' }
  | { readonly name: 'success'; readonly key: string; readonly url: string }
  | { readonly name: 'error' }

export interface BugReport {
  readonly fields: BugReportFields
  readonly change: (changed: Partial<BugReportFields>) => void
  readonly stage: BugReportStage
  readonly errorMessage: string
  readonly submit: (event: FormEvent) => void
  readonly pasteScreenshot: (event: ClipboardEvent) => void
  /** Back to the form with what was written. */
  readonly tryAgain: () => void
  /** An empty form. */
  readonly startOver: () => void
}

const EMPTY_FIELDS: BugReportFields = { title: '', description: '', severity: 'Minor', category: 'Other', screenshot: null }

function firstImage(event: ClipboardEvent): File | null {
  const images = Array.from(event.clipboardData?.items ?? []).filter((item) => item.type.startsWith('image/'))
  return images.map((item) => item.getAsFile()).find((file) => file !== null) ?? null
}

/** The report as the API takes it: the words, and where they were written. */
function useReportRequest(currentPage: string, consoleErrors: () => string[]) {
  const { user } = useUser()
  return ({ title, description, severity, category, screenshot }: BugReportFields): BugReportRequest => ({
    title: title.trim(),
    description: description.trim(),
    severity,
    category,
    screenshot_base64: screenshot || undefined,
    context: {
      url: window.location.href,
      page: currentPage,
      user_agent: navigator.userAgent,
      viewport: `${window.innerWidth}x${window.innerHeight}`,
      user_email: user?.primaryEmailAddress?.emailAddress,
      user_name: user?.fullName || undefined,
      console_errors: consoleErrors(),
      timestamp: new Date().toISOString(),
    },
  })
}

function readScreenshot(file: File, onRead: (image: string) => void): void {
  const reader = new FileReader()
  reader.onload = () => onRead(reader.result as string)
  reader.readAsDataURL(file)
}

export function useBugReport(currentPage: string, consoleErrors: () => string[]): BugReport {
  const requestOf = useReportRequest(currentPage, consoleErrors)
  const { mutate } = useSubmitBugReport()
  const [fields, setFields] = useState(EMPTY_FIELDS)
  const [stage, setStage] = useState<BugReportStage>({ name: 'form' })
  const [errorMessage, setErrorMessage] = useState('')

  const change = (changed: Partial<BugReportFields>) => setFields((current) => ({ ...current, ...changed }))
  const fail = (message: string) => {
    setStage({ name: 'error' })
    setErrorMessage(message)
  }

  const pasteScreenshot = (event: ClipboardEvent) => {
    const file = firstImage(event)
    if (!file) return
    if (file.size > MAX_SCREENSHOT_BYTES) {
      setErrorMessage('Screenshot must be under 5 MB')
      return
    }
    readScreenshot(file, (screenshot) => change({ screenshot }))
  }

  const answered = (data: BugReportResponse) => {
    if (data.success) setStage({ name: 'success', key: data.jira_key || '', url: data.jira_url || '' })
    else fail(data.message || 'Failed to create bug report')
  }
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!fields.title.trim() || !fields.description.trim()) return
    setStage({ name: 'loading' })
    setErrorMessage('')
    mutate(requestOf(fields), {
      onSuccess: answered,
      onError: (error: Error) => fail(error?.message || 'An unexpected error occurred'),
    })
  }

  const tryAgain = () => setStage({ name: 'form' })
  const startOver = () => {
    setFields(EMPTY_FIELDS)
    setStage({ name: 'form' })
    setErrorMessage('')
  }

  return { fields, change, stage, errorMessage, submit, pasteScreenshot, tryAgain, startOver }
}
