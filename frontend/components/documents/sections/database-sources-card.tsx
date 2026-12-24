'use client'

import { Database, Trash2 } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { useDatabaseKnowledge } from '@/hooks/use-database-knowledge'
import { dateValue } from '@/lib/dashboards/format'

import { ASK_ADMIN_TO_ADD_DATABASE, type DatabaseAddPermission } from './knowledge-head-actions'

export type DatabaseSource = ReturnType<typeof useDatabaseKnowledge>['sources'][number]

interface DatabaseSourcesCardProps {
  readonly sources: readonly DatabaseSource[]
  readonly loading: boolean
  /** The source every Database tab works on (PRD-160 S4). */
  readonly activeId: number | undefined
  readonly onSelect: (sourceId: number) => void
  readonly onSync: (sourceId: number) => void
  /** Opens the dialog that adds the first one; the page's head adds the rest (PRD-315 4.13). */
  readonly onAdd: () => void
  /** PRD-318 D8: only owners and admins may add a database ('unknown' while role loads). */
  readonly addPermission?: DatabaseAddPermission
  readonly onDelete: (source: { id: number; name: string }) => void
}

/**
 * The Database section's head card: the connected sources and the one chosen. When a source was last
 * read is written as "25 Feb, 16:02" by the formatter the dashboards use (PRD-315 2.10).
 */
export function DatabaseSourcesCard({
  sources,
  loading,
  activeId,
  onSelect,
  onSync,
  onAdd,
  addPermission = 'yes',
  onDelete,
}: DatabaseSourcesCardProps) {
  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Database className="w-5 h-5 text-info" />
          Database Knowledge Sources
        </CardTitle>
      </CardHeader>
      <CardContent>
        {loading ? (
          <div className="text-center py-8 text-muted-foreground">
            Loading database sources...
          </div>
        ) : sources.length === 0 ? (
          <div className="text-center py-12">
            <Database className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
            <h3 className="text-lg font-semibold mb-2">No database sources yet</h3>
            <p className="text-muted-foreground mb-4">
              Connect your databases to query them with natural language
            </p>
            {addPermission === 'yes' ? (
              <Button onClick={onAdd}>
                <Database className="w-4 h-4 mr-2" />
                Add Your First Database
              </Button>
            ) : addPermission === 'no' ? (
              <p className="text-sm text-muted-foreground">
                {ASK_ADMIN_TO_ADD_DATABASE}
              </p>
            ) : null}
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {sources.map((source) => (
              <div
                key={source.id}
                className={`p-4 border rounded-lg transition-colors ${
                  String(activeId) === String(source.id)
                    ? 'border-primary ring-1 ring-primary bg-primary/5'
                    : 'hover:border-primary/50'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelect(source.id)}
                  aria-pressed={String(activeId) === String(source.id)}
                  className="block w-full text-left rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                >
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <Database className="w-5 h-5 text-success" />
                      <span className="font-medium">{source.name}</span>
                    </div>
                    <Badge variant="outline">{source.dialect}</Badge>
                  </div>
                  <p className="text-sm text-muted-foreground mb-2">
                    {source.tables_count} tables • Last synced {dateValue(source.last_synced, true)}
                  </p>
                </button>
                <div className="flex gap-2">
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => onSync(source.id)}
                  >
                    Sync Schema
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    aria-label={`Delete ${source.name}`}
                    className="text-destructive hover:text-destructive hover:bg-destructive/10"
                    onClick={() => onDelete({ id: Number(source.id), name: String(source.name) })}
                  >
                    <Trash2 className="w-4 h-4" aria-hidden="true" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
