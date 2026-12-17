'use client'

/**
 * SaaS "Your session ended" modal, overlaid on the mounted page when an API request answers 401.
 *
 * Mirrors the Enterprise SessionEndedDialog pattern: the underlying page stays mounted behind a
 * dimmed backdrop, the dialog cannot be dismissed by Escape or clicking outside, and clicking
 * "Sign in again" saves any unsent chat draft for the signed-in user before navigating to
 * `/sign-in?redirect_url=<safe relative path>`.
 */
import { useRef } from 'react'

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { currentPath } from '@/lib/enterprise/auth-api'
import { keepChatDraft } from '@/lib/enterprise/kept-chat-draft'
import { SESSION_ENDED_BODY, SESSION_ENDED_TITLE, SIGN_IN_AGAIN } from '@/lib/enterprise/messages'

const SIGN_IN_PATH = '/sign-in'
const REDIRECT_PARAM = 'redirect_url'
const FALLBACK_REDIRECT = '/'
const PLACEHOLDER_ORIGIN = 'https://automatos.invalid'
const CONTROL_OR_SPACE = /[\s\x00-\x1f\x7f]/

/**
 * Validates `path` as a safe same-origin relative path to prevent open redirects and sign-in loops.
 * Rejects protocol-relative URLs (`//`), backslashes, whitespace/control chars, external origins,
 * and `/sign-in` itself; falls back to `'/'`.
 */
export function safeRelativeRedirectPath(path: string | null | undefined): string {
  if (typeof path !== 'string' || !path.startsWith('/') || path.startsWith('//')) {
    return FALLBACK_REDIRECT
  }
  if (path.includes('\\') || CONTROL_OR_SPACE.test(path)) {
    return FALLBACK_REDIRECT
  }
  try {
    const parsed = new URL(path, PLACEHOLDER_ORIGIN)
    if (parsed.origin !== PLACEHOLDER_ORIGIN || !parsed.pathname.startsWith('/')) {
      return FALLBACK_REDIRECT
    }
    if (parsed.pathname === SIGN_IN_PATH || parsed.pathname.startsWith(`${SIGN_IN_PATH}/`)) {
      return FALLBACK_REDIRECT
    }
    return `${parsed.pathname}${parsed.search}`
  } catch {
    return FALLBACK_REDIRECT
  }
}

/** Builds `/sign-in?redirect_url=<encoded safe relative path>` for SaaS re-authentication. */
export function saasSignInRedirectUrl(returnPath: string | null | undefined): string {
  const safePath = safeRelativeRedirectPath(returnPath)
  const query = new URLSearchParams({ [REDIRECT_PARAM]: safePath })
  return `${SIGN_IN_PATH}?${query.toString()}`
}

export interface SaasSessionEndedDialogProps {
  /** Navigation seam for tests; defaults to full browser navigation via `window.location.assign`. */
  readonly navigate?: (url: string) => void
}

export function SaasSessionEndedDialog({
  navigate = (url) => window.location.assign(url),
}: SaasSessionEndedDialogProps) {
  const navigatingRef = useRef(false)

  const handleSignInAgain = () => {
    if (navigatingRef.current) return
    navigatingRef.current = true
    keepChatDraft()
    navigate(saasSignInRedirectUrl(currentPath()))
  }

  return (
    <AlertDialog open>
      <AlertDialogContent
        className="max-w-md rounded-2xl"
        onEscapeKeyDown={(event) => event.preventDefault()}
      >
        <AlertDialogHeader>
          <AlertDialogTitle>{SESSION_ENDED_TITLE}</AlertDialogTitle>
          <AlertDialogDescription>{SESSION_ENDED_BODY}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogAction onClick={handleSignInAgain}>{SIGN_IN_AGAIN}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
