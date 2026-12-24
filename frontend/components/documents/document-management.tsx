'use client'

import { useState } from 'react'
import { motion } from 'framer-motion'
import { useInView } from 'react-intersection-observer'

import { PageHeader } from '@/components/shared/page-header'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import { useAreaEntrance } from '@/hooks/use-area-entrance'
import { useDocuments } from '@/hooks/use-document-api'
import { useIsStudio } from '@/hooks/use-studio-theme'
import { KB_SECTION_LABELS, KNOWLEDGE_BASE_NAME, type KbSection } from '@/lib/documents/sections'

import { DocumentsTeamFilter } from './sections/documents-team-filter'
import { KnowledgeHeadActions } from './sections/knowledge-head-actions'
import { KnowledgeSectionBody } from './sections/knowledge-section-body'
import { KnowledgeSectionRow } from './sections/knowledge-section-row'
import { KnowledgeUploadModal } from './sections/knowledge-upload-modal'
import type { BackendDocument } from './sections/types'
import { useDocumentUpload } from './sections/use-document-upload'
import { useKeptTeamFilter } from './sections/use-kept-team-filter'
import { useKnowledgeSection } from './sections/use-knowledge-section'

/** The area the five sections share, for their entrance (hooks/use-area-entrance.ts). */
const KNOWLEDGE_AREA = 'knowledge-base'

/**
 * The Knowledge Base page (`/documents`, and `/documents/<section>` beside it). PRD-291 §4.10 (US-204): the section
 * on screen comes from the address (`lib/documents/sections.ts`), so moving between Documents, Database, CodeGraph,
 * Knowledge Graph and Memory is navigation. The row of the five sections is drawn only where the chrome on screen
 * does not draw the menu's sub-entries (O2, US-206); where it is drawn, each is a link to its address.
 *
 * This shell draws the head with the section's one main button (PRD-315 4.13), the documents' team filter (Classic
 * above the sections, Studio inside Documents, PRD-244), the optional row and the section. Each section's body is its
 * own file under `./sections/`. The page has no number cards (PRD-291 §4.11, D1): the Documents section's Processing
 * tab carries the count of unfinished documents.
 * The page mounts again on every move between sections, so the chosen team, the open tab inside Documents and inside
 * Database, and the chosen database source are kept per workspace for as long as the app is open
 * (`./sections/use-kept-choice.ts`), as they were while the page stayed mounted; and the sections' entrance plays on
 * arriving in the Knowledge Base, not on a move between its sections (`hooks/use-area-entrance.ts`).
 */
export function DocumentManagement() {
  const section = useKnowledgeSection()
  const isStudio = useIsStudio()
  const rowShown = !useSubEntriesDrawn()
  const { workspace, canEdit, isLoading: workspaceLoading } = useWorkspace()
  // PRD-318 D8: tri-state permission — fail closed once loaded when not owner/admin; render nothing while loading.
  const databaseAddPermission: 'yes' | 'no' | 'unknown' = workspaceLoading
    ? 'unknown'
    : isWorkspaceManager(workspace?.role)
      ? 'yes'
      : 'no'
  // PRD-158 S3: page-level team filter (also the agent-eye-view scope). Kept across the sections' addresses.
  const [teamFilter, setTeamFilter] = useKeptTeamFilter(workspace?.id)
  const {
    data: documents = [],
    isLoading: documentsLoading,
    // isLoadingError, not isError: a failed background poll keeps the loaded list on screen.
    isLoadingError: documentsError,
    error: documentsErrorDetail,
    refetch: refreshDocuments,
  } = useDocuments(teamFilter ?? undefined)
  const typedDocuments = documents as BackendDocument[]
  const upload = useDocumentUpload()
  // The section whose dialog (upload, add a database, index a repository) is open: the head's button and the section
  // itself both open it. A move to another section leaves it closed.
  const [addingIn, setAddingIn] = useState<KbSection | null>(null)
  const adding = addingIn === section
  const changeAdding = (open: boolean) => setAddingIn(open ? section : null)

  const [ref, inView] = useInView({
    triggerOnce: true,
    threshold: 0.1,
  })
  // The sections' entrance plays on arriving in the Knowledge Base, not on a move between its sections.
  const entrance = useAreaEntrance(KNOWLEDGE_AREA)

  const teamFilterBar = (
    <DocumentsTeamFilter teamFilter={teamFilter} onTeamFilterChange={setTeamFilter} />
  )

  return (
    <div className="space-y-8">
      {/* Header */}
      <div ref={ref}>
        <PageHeader
          title={KB_SECTION_LABELS[section]}
          titleAccent=""
          eyebrow={`${KNOWLEDGE_BASE_NAME} · what your agents know`}
          lede="Documents, code repositories, and references your agents can read. Add a source, scope who sees it, and your workforce becomes more accurate with every search."
          actions={
            <KnowledgeHeadActions
              section={section}
              uploading={upload.uploading}
              canEdit={canEdit}
              databaseAddPermission={databaseAddPermission}
              onAdd={() => changeAdding(true)}
            />
          }
        />
      </div>

      {/* Classic keeps its order: the team filter above the sections. */}
      {!isStudio && teamFilterBar}

      <motion.div
        initial={entrance ? { opacity: 0, y: 20 } : false}
        animate={inView ? { opacity: 1, y: 0 } : {}}
        transition={{ duration: 0.8, delay: 0.4 }}
        className="space-y-6"
      >
        {rowShown && <KnowledgeSectionRow current={section} />}
        <KnowledgeSectionBody
          section={section}
          adding={adding}
          onAddingChange={changeAdding}
          team={teamFilter}
          documents={typedDocuments}
          isLoading={documentsLoading}
          isError={documentsError}
          error={documentsErrorDetail}
          teamFilterBar={isStudio ? teamFilterBar : null}
          canEdit={canEdit}
          onRefreshDocuments={refreshDocuments}
        />
      </motion.div>

      <KnowledgeUploadModal open={section === 'documents' && adding} onClose={() => changeAdding(false)} onUpload={upload.uploadFiles} />
    </div>
  )
}
