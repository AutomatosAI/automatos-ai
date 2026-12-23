'use client'

/**
 * PRD-301 §4.7 — the one tone the look editor shows. The Colours card edits it and the preview paints it, so a
 * colour changed is always a colour seen. It starts at the person's own tone (Dark when the app is dark) until they
 * pick one on either switch.
 */
import { useTheme } from 'next-themes'
import { createContext, useContext, useMemo, useState, type ReactNode } from 'react'

import type { StudioTone } from '@/lib/studio-look/contract'

interface EditingTone {
  readonly tone: StudioTone
  setTone(tone: StudioTone): void
}

const EditingToneContext = createContext<EditingTone | null>(null)

export function EditingToneProvider({ children }: { readonly children: ReactNode }) {
  const { resolvedTheme } = useTheme()
  const [picked, setTone] = useState<StudioTone | null>(null)
  const tone: StudioTone = picked ?? (resolvedTheme === 'dark' ? 'dark' : 'light')
  const value = useMemo(() => ({ tone, setTone }), [tone])
  return <EditingToneContext.Provider value={value}>{children}</EditingToneContext.Provider>
}

export function useEditingTone(): EditingTone {
  const editing = useContext(EditingToneContext)
  if (!editing) throw new Error('useEditingTone must be used inside the look editor')
  return editing
}
