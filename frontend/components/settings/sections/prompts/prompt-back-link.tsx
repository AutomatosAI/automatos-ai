'use client'

/**
 * PRD-294 §4.8 — the link from an opened prompt back to the list. It is a plain link: going back closes the prompt
 * (`openPromptOf`), so with its text unsaved the page's one leave question asks first (Save, Discard or Stay), as it
 * does for every other way out.
 */
import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { cn } from '@/lib/utils'

import { BACK_TO_LIST } from './copy'
import { promptsHref } from './prompt-model'

const LINK_CLASS = cn('inline-flex w-fit items-center gap-1.5 rounded-sm text-[13px] font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)

export function PromptBackLink() {
  return (
    <Link href={promptsHref()} className={LINK_CLASS} data-testid="prompt-back-link">
      <ArrowLeft className="h-[15px] w-[15px]" aria-hidden="true" />
      {BACK_TO_LIST}
    </Link>
  )
}
