'use client'

import React, { useState, useEffect, useCallback, useRef } from 'react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Star,
  Trash2,
  Upload,
  Edit3,
  Check,
  X,
  Database,
  BarChart,
  FileUp,
} from 'lucide-react'
import { toast } from 'sonner'
import { ErrorState } from '@/components/shared/error-state'
import { FigureLine } from '@/components/shared/figure-line'
import { apiClient } from '@/lib/api-client'
import { DeleteExampleQuestion } from './delete-questions'
import { exampleFigures } from './section-figures'

interface TrainingExample {
  id: number
  question: string
  sql: string
  tables_used: string[]
  is_verified: boolean
  verification_source: string
  usage_count: number
  last_used_at: string | null
  created_at: string | null
  metadata: Record<string, any>
}

interface ExampleStats {
  total_examples: number
  verified_count: number
  unverified_count: number
  auto_generated_count: number
  most_used_examples: any[]
}

interface TrainingExamplesManagerProps {
  sourceId: number
}

/** The filter's choices the server cannot make itself: it only knows "verified only". */
function shownExamples(examples: TrainingExample[], filter: string): TrainingExample[] {
  if (filter === 'unverified') return examples.filter((example) => !example.is_verified)
  if (filter === 'auto') return examples.filter((example) => example.verification_source === 'auto')
  return examples
}

/** What was pasted, as a list; null when it is not JSON. */
function parsedExamples(text: string): unknown[] | null {
  try {
    const parsed: unknown = JSON.parse(text)
    return Array.isArray(parsed) ? parsed : [parsed]
  } catch {
    return null
  }
}

export function TrainingExamplesManager({ sourceId }: TrainingExamplesManagerProps) {
  const [examples, setExamples] = useState<TrainingExample[]>([])
  const [stats, setStats] = useState<ExampleStats | null>(null)
  const [loading, setLoading] = useState(true)
  /** The list could not be read, which is not the same as having none. */
  const [loadFailed, setLoadFailed] = useState(false)
  const [filter, setFilter] = useState('all')
  const [editingId, setEditingId] = useState<number | null>(null)
  const [editSql, setEditSql] = useState('')
  const [deleteId, setDeleteId] = useState<number | null>(null)
  const [showImport, setShowImport] = useState(false)
  const [importText, setImportText] = useState('')

  /** Counts the reads of the list, so an older answer cannot replace the one for the filter chosen since. */
  const lastRead = useRef(0)
  const examplesPath = `/api/knowledge/sources/database/${sourceId}/examples`

  const fetchExamples = useCallback(async () => {
    lastRead.current += 1
    const thisRead = lastRead.current
    try {
      const read = await apiClient.get<TrainingExample[]>(
        `${examplesPath}?verified_only=${filter === 'verified'}`
      )
      if (thisRead !== lastRead.current) return
      setExamples(shownExamples(read, filter))
      setLoadFailed(false)
    } catch (err) {
      console.error('Failed to fetch examples:', err)
      if (thisRead !== lastRead.current) return
      setExamples([])
      setLoadFailed(true)
    }
  }, [examplesPath, filter])

  const fetchStats = useCallback(async () => {
    try {
      setStats(await apiClient.get<ExampleStats>(`${examplesPath}/stats`))
    } catch (err) {
      console.error('Failed to fetch stats:', err)
      setStats(null)
    }
  }, [examplesPath])

  const reload = useCallback(() => {
    setLoading(true)
    void Promise.all([fetchExamples(), fetchStats()]).finally(() => setLoading(false))
  }, [fetchExamples, fetchStats])

  useEffect(reload, [reload])

  const handleVerify = async (exampleId: number) => {
    try {
      await apiClient.put(`${examplesPath}/${exampleId}/verify`)
      toast.success('Example marked as Golden SQL')
      fetchExamples()
      fetchStats()
    } catch (err) {
      toast.error('Failed to verify example')
    }
  }

  /** Rejects when it was refused, after saying so, which keeps the question open to try again. */
  const handleDelete = async () => {
    if (!deleteId) return
    try {
      await apiClient.delete(`${examplesPath}/${deleteId}`)
      toast.success('Example deleted')
      fetchExamples()
      fetchStats()
    } catch (err) {
      toast.error('Failed to delete example')
      throw err
    }
  }

  const handleSaveEdit = async (exampleId: number) => {
    try {
      await apiClient.put(`${examplesPath}/${exampleId}`, { sql: editSql })
      toast.success('SQL updated')
      setEditingId(null)
      fetchExamples()
    } catch (err) {
      toast.error('Failed to update')
    }
  }

  const handleImport = async () => {
    const pasted = parsedExamples(importText)
    if (pasted === null) {
      toast.error('Invalid JSON. Expected array of {question, sql} objects.')
      return
    }
    try {
      const result = await apiClient.post<{ imported: number; total: number }>(
        `${examplesPath}/import`,
        { examples: pasted }
      )
      toast.success(`Imported ${result.imported} of ${result.total} examples`)
      setShowImport(false)
      setImportText('')
      fetchExamples()
      fetchStats()
    } catch (err) {
      toast.error('Failed to import examples')
    }
  }

  return (
    <div className="space-y-4">
      {stats && <FigureLine label="Training example figures" figures={exampleFigures(stats)} />}

      {/* Controls */}
      <div className="flex items-center gap-3">
        <Select value={filter} onValueChange={setFilter}>
          <SelectTrigger aria-label="Filter training examples" className="w-[160px]">
            <SelectValue placeholder="Filter" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All</SelectItem>
            <SelectItem value="verified">Verified Only</SelectItem>
            <SelectItem value="unverified">Unverified</SelectItem>
            <SelectItem value="auto">Auto-generated</SelectItem>
          </SelectContent>
        </Select>

        <Button
          variant="outline"
          size="sm"
          onClick={() => setShowImport(!showImport)}
        >
          <FileUp className="h-4 w-4 mr-1" />
          Import
        </Button>
      </div>

      {/* Import Panel */}
      {showImport && (
        <Card className="glass-card">
          <CardContent className="p-4 space-y-3">
            <p className="text-sm text-muted-foreground">
              Paste JSON array of examples: [{'"question"'}: ..., {'"sql"'}: ...]
            </p>
            <Textarea
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder='[{"question": "top customers", "sql": "SELECT ..."}]'
              rows={4}
              className="font-mono text-xs"
            />
            <div className="flex gap-2">
              <Button size="sm" onClick={handleImport}>
                Import
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => setShowImport(false)}
              >
                Cancel
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Examples List */}
      {loading ? (
        <div className="space-y-3">
          {[1, 2, 3].map((i) => (
            <Card key={i} className="glass-card animate-pulse">
              <CardContent className="p-4">
                <div className="h-4 bg-muted rounded w-3/4 mb-2" />
                <div className="h-3 bg-muted rounded w-1/2" />
              </CardContent>
            </Card>
          ))}
        </div>
      ) : loadFailed ? (
        <ErrorState title="Training examples could not be loaded" description="Try again in a moment." onRetry={reload} />
      ) : examples.length === 0 ? (
        <Card className="glass-card">
          <CardContent className="p-8 text-center text-muted-foreground">
            <Database className="h-10 w-10 mx-auto mb-3 opacity-50" />
            <p>No training examples yet.</p>
            <p className="text-xs mt-1">
              Query your database to auto-generate examples, or import them.
            </p>
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-2">
          {examples.map((ex) => (
            <Card key={ex.id} className="glass-card">
              <CardContent className="p-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      {ex.is_verified ? (
                        <Star className="h-4 w-4 text-warning fill-yellow-500 shrink-0" />
                      ) : (
                        <Star className="h-4 w-4 text-muted-foreground shrink-0" />
                      )}
                      <span className="text-sm font-medium truncate">
                        {ex.question}
                      </span>
                      {ex.verification_source === 'auto' && (
                        <Badge variant="secondary" className="text-[10px] px-1">
                          auto
                        </Badge>
                      )}
                      {ex.usage_count > 0 && (
                        <Badge variant="outline" className="text-[10px] px-1">
                          used {ex.usage_count}x
                        </Badge>
                      )}
                    </div>

                    {editingId === ex.id ? (
                      <div className="space-y-2">
                        <Textarea
                          value={editSql}
                          onChange={(e) => setEditSql(e.target.value)}
                          className="font-mono text-xs"
                          rows={3}
                        />
                        <div className="flex gap-1">
                          <Button aria-label="Save SQL edit"
                            size="sm"
                            variant="ghost"
                            onClick={() => handleSaveEdit(ex.id)}
                          >
                            <Check className="h-3 w-3" aria-hidden="true" />
                          </Button>
                          <Button aria-label="Cancel SQL edit"
                            size="sm"
                            variant="ghost"
                            onClick={() => setEditingId(null)}
                          >
                            <X className="h-3 w-3" aria-hidden="true" />
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <pre className="text-xs text-muted-foreground font-mono bg-muted/50 rounded p-2 overflow-x-auto whitespace-pre-wrap">
                        {ex.sql.length > 300
                          ? ex.sql.substring(0, 300) + '...'
                          : ex.sql}
                      </pre>
                    )}
                  </div>

                  <div className="flex flex-col gap-1 shrink-0">
                    {!ex.is_verified && (
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-7 w-7 p-0"
                        title="Verify (Golden SQL)" aria-label="Verify (Golden SQL)"
                        onClick={() => handleVerify(ex.id)}
                      >
                        <Star className="h-3.5 w-3.5 text-warning" aria-hidden="true" />
                      </Button>
                    )}
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 w-7 p-0"
                      title="Edit SQL" aria-label="Edit SQL"
                      onClick={() => {
                        setEditingId(ex.id)
                        setEditSql(ex.sql)
                      }}
                    >
                      <Edit3 className="h-3.5 w-3.5" aria-hidden="true" />
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 w-7 p-0 text-destructive"
                      title="Delete" aria-label="Delete"
                      onClick={() => setDeleteId(ex.id)}
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      <DeleteExampleQuestion
        target={examples.find((ex) => ex.id === deleteId) ?? null}
        onClose={() => setDeleteId(null)}
        onDelete={handleDelete}
      />
    </div>
  )
}
