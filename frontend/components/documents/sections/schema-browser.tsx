'use client'

import { useEffect, useState } from 'react'
import { Database } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'

/**
 * The Database section's Schema Browser tab: the chosen source's tables and their columns. Moved unchanged from
 * document-management.tsx, where it was drawn inline.
 */
export function SchemaBrowser({ sourceId, getSchemaMetadata }: { sourceId?: number; getSchemaMetadata: (id: number) => Promise<any> }) {
  const [schema, setSchema] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [expandedTable, setExpandedTable] = useState<string | null>(null)

  useEffect(() => {
    if (!sourceId) return
    // An answer that lands after another source was chosen is not shown as that source's.
    let current = true
    setLoading(true)
    setError(null)
    getSchemaMetadata(sourceId)
      .then((data) => { if (current) setSchema(data) })
      .catch((err) => { if (current) setError(err?.message || 'Failed to load schema') })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [sourceId])

  if (!sourceId) {
    return (
      <Card className="glass-card">
        <CardContent className="p-8 text-center text-muted-foreground">
          <Database className="h-10 w-10 mx-auto mb-3 opacity-50" />
          <p>Connect a database first to browse the schema.</p>
        </CardContent>
      </Card>
    )
  }

  if (loading) {
    return (
      <Card className="glass-card">
        <CardContent className="p-8 text-center text-muted-foreground">
          <div className="animate-spin h-8 w-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-3" />
          <p>Loading schema...</p>
        </CardContent>
      </Card>
    )
  }

  if (error) {
    return (
      <Card className="glass-card">
        <CardContent className="p-8 text-center text-destructive">
          <p>{error}</p>
        </CardContent>
      </Card>
    )
  }

  const tables: any[] = schema?.tables || schema?.schema?.tables || []

  return (
    <div className="space-y-3">
      <Card className="glass-card">
        <CardHeader className="pb-3">
          <CardTitle className="text-lg flex items-center gap-2">
            <Database className="h-5 w-5" />
            Schema — {tables.length} table{tables.length !== 1 ? 's' : ''}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          {tables.length === 0 && (
            <p className="text-muted-foreground text-sm">No tables found. Try syncing the schema.</p>
          )}
          {tables.map((table: any) => {
            const name = table.name || table.table_name
            const columns: any[] = table.columns || []
            const isExpanded = expandedTable === name
            return (
              <div key={name} className="border border-border/50 rounded-lg overflow-hidden">
                <button
                  className="w-full flex items-center justify-between p-3 hover:bg-secondary/30 transition-colors text-left"
                  onClick={() => setExpandedTable(isExpanded ? null : name)}
                >
                  <span className="font-medium text-sm">{name}</span>
                  <Badge variant="outline" className="text-xs">
                    {columns.length} col{columns.length !== 1 ? 's' : ''}
                  </Badge>
                </button>
                {isExpanded && columns.length > 0 && (
                  <div className="border-t border-border/50 bg-secondary/10">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-muted-foreground">
                          <th className="text-left p-2 pl-4">Column</th>
                          <th className="text-left p-2">Type</th>
                          <th className="text-left p-2">Nullable</th>
                          <th className="text-left p-2">Key</th>
                        </tr>
                      </thead>
                      <tbody>
                        {columns.map((col: any) => (
                          <tr key={col.name || col.column_name} className="border-t border-border/30">
                            <td className="p-2 pl-4 font-mono">{col.name || col.column_name}</td>
                            <td className="p-2 text-muted-foreground">{col.type || col.data_type}</td>
                            <td className="p-2 text-muted-foreground">{col.nullable ? 'Yes' : 'No'}</td>
                            <td className="p-2">
                              {col.is_primary_key && <Badge className="text-[10px] bg-warning/20 text-warning border-warning/30">PK</Badge>}
                              {col.is_foreign_key && <Badge className="text-[10px] bg-info/20 text-info border-info/30 ml-1">FK</Badge>}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )
          })}
        </CardContent>
      </Card>
    </div>
  )
}
