'use client'

import { useRef } from 'react'
import { Database, Github, Network, Upload, type LucideIcon } from 'lucide-react'

import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import type { KbSection } from '@/lib/documents/sections'

import { UPLOAD_DOCUMENTS, VIEWER_READS_ONLY } from '../library/library-copy'

import { ADD_DATABASE, IMPORT_GRAPH, INDEX_REPO } from './copy'
import { useGraphImport } from './use-graph-import'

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

interface HeadButtonProps {
  readonly icon: LucideIcon
  readonly label: string
  /** The label while the action is in flight. */
  readonly busyLabel?: string
  readonly busy?: boolean
  readonly disabled?: boolean
  readonly title?: string
  readonly onClick: () => void
}

function HeadButton({ icon: Icon, label, busyLabel, busy = false, disabled = false, title, onClick }: HeadButtonProps) {
  return (
    <Button type="button" className={TOUCH_TARGET} onClick={onClick} disabled={busy || disabled} title={title}>
      <Icon className={`w-4 h-4 mr-2 ${busy ? 'animate-spin' : ''}`} aria-hidden="true" />
      {busy ? busyLabel : label}
    </Button>
  )
}

/** Sends a chosen graph file to the Knowledge Graph. */
function ImportGraph() {
  const graphFileRef = useRef<HTMLInputElement>(null)
  const { importing, importGraph } = useGraphImport(graphFileRef)
  return (
    <>
      <input ref={graphFileRef} type="file" accept=".json" aria-label="Graph file" onChange={importGraph} className="hidden" />
      <HeadButton icon={Network} label={IMPORT_GRAPH} busyLabel="Importing..." busy={importing} onClick={() => graphFileRef.current?.click()} />
    </>
  )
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
