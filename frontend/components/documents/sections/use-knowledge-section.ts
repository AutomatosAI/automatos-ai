'use client'

import { useEffect } from 'react'
import { usePathname, useRouter } from 'next/navigation'

import { DEFAULT_KB_SECTION, KNOWLEDGE_BASE_HREF, sectionOf, type KbSection } from '@/lib/documents/sections'

const UNDER_THE_PAGE = `${KNOWLEDGE_BASE_HREF}/`

/**
 * PRD-291 §4.10 (US-204) — the Knowledge Base section the address names. Moving between sections is navigation, so
 * Back, Forward and a reload keep the section. An address under `/documents` that names no section shows Documents
 * and is replaced with `/documents`, so the page is never blank and the address never lies.
 */
export function useKnowledgeSection(): KbSection {
  const pathname = usePathname()
  const router = useRouter()
  const named = sectionOf(pathname)
  const unknown = named === null && pathname !== null && pathname.startsWith(UNDER_THE_PAGE)

  useEffect(() => {
    if (unknown) router.replace(KNOWLEDGE_BASE_HREF)
  }, [unknown, router])

  return named ?? DEFAULT_KB_SECTION
}
