'use client'

import { Database, Github, Upload } from 'lucide-react'

import type { KbSection } from '@/lib/documents/sections'

import { UPLOAD_DOCUMENTS, VIEWER_READS_ONLY } from '../library/library-copy'

import { ADD_DATABASE, INDEX_REPO } from './copy'
import { HeadButton } from './head-button'
import { ImportGraph } from './import-graph'

export const ASK_ADMIN_TO_ADD_DATABASE = 'Ask an owner or admin to add a database.'
export type DatabaseAddPermission = 'yes' | 'no' | 'unknown'

interface KnowledgeHeadActionsProps {
  /** The section on screen: the head has its one main action, or none. */
  readonly section: KbSection
  /** Whether an upload is in flight. */
  readonly uploading: boolean
  /** False for a viewer: Upload is disabled. */
  readonly canEdit: boolean
  /** PRD-318 D8: only owners and admins can add a database ('unknown' while workspace role loads). */
  readonly databaseAddPermission?: DatabaseAddPermission
  /** Opens the section's own dialog: upload, add a database, index a repository. */
  readonly onAdd: () => void
}

/**
 * PRD-315 4.13: the Knowledge Base head's one main button, which adds what the section on screen holds. Memory is
 * written by agents as they work, so it has none.
 */
export function KnowledgeHeadActions({
  section,
  uploading,
  canEdit,
  databaseAddPermission = 'yes',
  onAdd,
}: KnowledgeHeadActionsProps) {
  switch (section) {
    case 'documents':
      return (
        <HeadButton
          icon={Upload} label={UPLOAD_DOCUMENTS} busyLabel="Uploading..." busy={uploading}
          disabled={!canEdit} title={canEdit ? undefined : VIEWER_READS_ONLY} onClick={onAdd}
        />
      )
    case 'database':
      if (databaseAddPermission === 'unknown') return null
      return databaseAddPermission === 'yes' ? (
        <HeadButton icon={Database} label={ADD_DATABASE} onClick={onAdd} />
      ) : (
        <p className="text-sm text-muted-foreground">{ASK_ADMIN_TO_ADD_DATABASE}</p>
      )
    case 'codegraph':
      return <HeadButton icon={Github} label={INDEX_REPO} onClick={onAdd} />
    case 'knowledge-graph':
      return <ImportGraph />
    case 'memory':
      return null
  }
}
