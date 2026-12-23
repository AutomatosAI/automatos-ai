'use client'

/**
 * PRD-316 §4.3 — the document on this page, read and hashed here. Until that is done, and whenever it does not
 * match what the server named, there is nothing to sign.
 */
import { useEffect, useState } from 'react'

import type { ChangeDetail } from '@/lib/api/changes'
import { readChange } from '@/lib/changes/approval'
import type { ReadChange } from '@/lib/changes/approval'
import { CanonicalError } from '@/lib/changes/canonical'

export const CANNOT_CHECK = 'This page could not check the change, so it cannot be signed here. Reload the page.'

export interface ChangeOnPage {
  readonly read: ReadChange | null
  /** Why the document cannot be shown for signing; null when it can, or while it is being read. */
  readonly problem: string | null
}

const NOTHING: ChangeOnPage = { read: null, problem: null }

export function useReadChange({ document, hash }: Pick<ChangeDetail, 'document' | 'hash'>): ChangeOnPage {
  const [answer, setAnswer] = useState<ChangeOnPage & { readonly of: string | null }>({ ...NOTHING, of: null })
  const key = document === null ? null : `${hash}\n${document}`
  useEffect(() => {
    if (document === null) return undefined
    let current = true
    const settle = (result: ChangeOnPage) => { if (current) setAnswer({ ...result, of: key }) }
    readChange(document, hash).then(
      (read) => settle({ read, problem: null }),
      (error: unknown) => {
        console.error('[changes] the change on the page could not be checked', error)
        settle({ read: null, problem: error instanceof CanonicalError ? error.message : CANNOT_CHECK })
      },
    )
    return () => { current = false }
  }, [document, hash, key])
  // An answer about an earlier document is never used for the one on the page now.
  return answer.of === key ? answer : NOTHING
}
