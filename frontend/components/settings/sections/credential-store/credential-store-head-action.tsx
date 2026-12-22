'use client'

/**
 * PRD-293 US-407 — Credentials' one head action, "Add a credential": it opens the add form in place
 * (`?open=new`). Drawn for a person who may change credentials only.
 */
import Link from 'next/link'
import { Plus } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/settings/parts/chips'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'

import { ADD_A_CREDENTIAL, NEW_VALUE } from './copy'
import { openCredentialHref } from './credential-list-row'

export function CredentialStoreHeadAction({ readOnly }: SectionBodyProps) {
  if (readOnly) return null
  return (
    <Button asChild className={PART_BUTTON}>
      <Link href={openCredentialHref(NEW_VALUE)} data-testid="credentials-add-action">
        <Plus className="h-[15px] w-[15px]" aria-hidden="true" />
        {ADD_A_CREDENTIAL}
      </Link>
    </Button>
  )
}
