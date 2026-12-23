'use client'

import { MainLayout } from '@/components/layout/main-layout'
import { DocumentManagement } from '@/components/documents/document-management'
import { usePageAPI } from '@/hooks/use-page-api'

/**
 * PRD-291 §4.10 (US-204) — the Knowledge Base's other sections: `/documents/database`, `/documents/codegraph`,
 * `/documents/knowledge-graph` and `/documents/memory`, beside `/documents` (../page.tsx, Documents). The same page
 * reads its section from the address (lib/documents/sections.ts); any other segment shows Documents and is replaced
 * with `/documents`. One catch-all rather than four folders, so an unknown address reaches the page too, never the
 * 404. A theme's `/documents` page never matches here (ThemeSlot's match is exact on segments, ../layout.tsx), so
 * these addresses always draw the core page, inside the theme's frame.
 */
export default function DocumentsSectionPage() {
  usePageAPI('documents')

  return (
    <MainLayout>
      <DocumentManagement />
    </MainLayout>
  )
}
