'use client'

import { useEffect, useState } from 'react'
import { History } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'

/**
 * The Database section's Audit History tab: the queries run against the chosen source. Moved unchanged from
 * document-management.tsx, where it was drawn inline.
 */
export function AuditHistory({ sourceId }: { sourceId?: number }) {
  const [entries, setEntries] = useState<any[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!sourceId) return
    // An answer that lands after another source was chosen is not shown as that source's.
    let current = true
    setLoading(true)
    setError(null)
    import('@/lib/api-client').then(({ default: apiClient }) =>
      apiClient.request(`/api/knowledge/sources/database/${sourceId}/audit`)
    )
      .then((data: any) => { if (current) setEntries(Array.isArray(data) ? data : []) })
      .catch((err: any) => { if (current) setError(err?.message || 'Failed to load audit history') })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [sourceId])

  if (!sourceId) {
    return (
      <Card className="glass-card">
        <CardContent className="p-8 text-center text-muted-foreground">
          <History className="h-10 w-10 mx-auto mb-3 opacity-50" />
          <p>Connect a database first to view query audit history.</p>
        </CardContent>
      </Card>
    )
  }

  if (loading) {
    return (
      <Card className="glass-card">
        <CardContent className="p-8 text-center text-muted-foreground">
          <div className="animate-spin h-8 w-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-3" />
          <p>Loading audit history...</p>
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

  return (
    <Card className="glass-card">
      <CardHeader className="pb-3">
        <CardTitle className="text-lg flex items-center gap-2">
          <History className="h-5 w-5" />
          Query Audit History
        </CardTitle>
      </CardHeader>
      <CardContent>
        {entries.length === 0 ? (
          <p className="text-muted-foreground text-sm text-center py-4">No queries recorded yet.</p>
        ) : (
          <div className="space-y-2">
            {entries.map((entry: any) => (
              <div key={entry.id} className="border border-border/50 rounded-lg p-3 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium truncate max-w-[70%]">
                    {entry.natural_language_query || (entry.generated_sql ? '(direct SQL)' : '(no longer kept)')}
                  </span>
                  <div className="flex items-center gap-2">
                    {entry.execution_time_ms != null && (
                      <span className="text-xs text-muted-foreground">{entry.execution_time_ms}ms</span>
                    )}
                    <Badge
                      variant="outline"
                      className={entry.success
                        ? 'bg-success/10 text-success border-success/20 text-xs'
                        : 'bg-destructive/10 text-destructive border-destructive/20 text-xs'}
                    >
                      {entry.success ? 'Success' : 'Failed'}
                    </Badge>
                  </div>
                </div>
                {entry.generated_sql && (
                  <pre className="text-xs font-mono bg-secondary/30 rounded p-2 overflow-x-auto whitespace-pre-wrap">
                    {entry.generated_sql}
                  </pre>
                )}
                <div className="flex items-center gap-3 text-xs text-muted-foreground">
                  {entry.row_count != null && <span>{entry.row_count} rows</span>}
                  {entry.confidence_score != null && <span>Confidence: {(entry.confidence_score * 100).toFixed(0)}%</span>}
                  {entry.created_at && <span>{new Date(entry.created_at).toLocaleString()}</span>}
                </div>
                {entry.error_message && (
                  <p className="text-xs text-destructive mt-1">{entry.error_message}</p>
                )}
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
