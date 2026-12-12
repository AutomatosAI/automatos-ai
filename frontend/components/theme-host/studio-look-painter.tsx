'use client'

/**
 * PRD-301 §4.4 (US-204) — paints Studio's look on <html> while the style is exactly Studio.
 *
 * Mounted beside the theme look runtime (components/providers.tsx) and always mounted, so a style switched
 * in place never changes the tree's shape (M69); it renders nothing. While the style is Studio and the
 * resolved look has answered, it sets the look's properties for the current tone and its two attributes
 * (lib/studio-look/paint.ts, applied by lib/studio-look/apply.ts), repaints when the tone or the answer
 * changes, switches off the root layout's first-paint <style> (the browser owns the look from then on),
 * and keeps the cookie copy for the next first paint. A look of null, or leaving Studio (Classic, or an
 * installed theme with its own looks), takes off everything it set. It never paints before the answer:
 * until then the first paint stays.
 */
import { useEffect, useRef } from 'react'
import { useTheme } from 'next-themes'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useResolvedStudioLook, useStudioLookApplies } from '@/hooks/use-resolved-studio-look'
import { useUser } from '@/lib/auth-hooks'
import {
  applyStudioLook,
  clearStudioLook,
  NOTHING_PAINTED,
  retireFirstPaintStyle,
  type PaintedStudioLook,
} from '@/lib/studio-look/apply'
import type { StudioLook, StudioTone } from '@/lib/studio-look/contract'
import { clearStudioLookCookie, writeStudioLookCookie } from '@/lib/studio-look/cookie'
import { STUDIO_WEB_FONTS } from '@/lib/studio-look/fonts'
import { studioLookAttributes, studioLookVars } from '@/lib/studio-look/paint'

/** The tone next-themes resolved to; null before it knows. */
function useStudioTone(): StudioTone | null {
  const { resolvedTheme } = useTheme()
  return resolvedTheme === 'light' || resolvedTheme === 'dark' ? resolvedTheme : null
}

/** Whom the cookie copy is kept for: the open workspace and the signed-in user; null while either is unknown. */
function useCopyScope(): { readonly workspaceId: string; readonly userId: string | null } | null {
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const { user, isLoaded, isSignedIn } = useUser()
  if (workspaceId === null || !isLoaded || isSignedIn !== true) return null
  return { workspaceId, userId: user?.id ?? null }
}

/** Paints `look` (or takes the look off when it is null). */
function paintLook(look: StudioLook | null, tone: StudioTone, previous: PaintedStudioLook): PaintedStudioLook {
  const root = document.documentElement
  if (look === null) return clearStudioLook(root, previous)
  return applyStudioLook(root, studioLookVars(look, tone, STUDIO_WEB_FONTS), studioLookAttributes(look), previous)
}

export function StudioLookPainter(): null {
  const applies = useStudioLookApplies()
  const { data } = useResolvedStudioLook()
  const tone = useStudioTone()
  const scope = useCopyScope()
  const painted = useRef<PaintedStudioLook>(NOTHING_PAINTED)
  const answered = applies && data !== undefined

  useEffect(() => {
    if (!applies) {
      painted.current = clearStudioLook(document.documentElement, painted.current)
      return
    }
    if (data === undefined || tone === null) return
    retireFirstPaintStyle(document)
    painted.current = paintLook(data.look, tone, painted.current)
  }, [applies, data, tone])

  const copyWorkspace = scope?.workspaceId ?? null
  const copyUser = scope?.userId ?? null
  useEffect(() => {
    if (!answered || copyWorkspace === null || data === undefined) return
    if (data.look === null) clearStudioLookCookie()
    else writeStudioLookCookie(copyWorkspace, copyUser, data.look)
  }, [answered, data, copyWorkspace, copyUser])

  useEffect(() => {
    const held = painted
    return () => {
      held.current = clearStudioLook(document.documentElement, held.current)
    }
  }, [])
  return null
}
