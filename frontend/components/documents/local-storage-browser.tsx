'use client'

import React, { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  ArrowLeft,
  File,
  FileText,
  Search,
  Upload,
  Download,
  Trash2,
  Eye,
  CheckCircle,
  Clock,
  MoreVertical
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Checkbox } from '@/components/ui/checkbox'
import { TeamMultiSelect } from './team-multi-select'
import { useBulkUpdateTeamAccess } from '@/hooks/use-teams'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { ListEnd } from '@/components/shared/list-end'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useViewMode } from '@/hooks/use-view-mode'

interface LocalDocument {
  id: number
  filename: string
  file_type?: string
  file_size?: number
  status?: string
  chunk_count?: number
  upload_date?: string
  team_access?: string[]
  // F086: how much of the file's text the knowledge base holds
  kept_pct?: number
  partial?: boolean
}

const PARTIAL_HINT = "Part of this file's text did not make it into the knowledge base — agents cannot find what is missing. Upload the file again to index it in full, then remove this copy."

interface LocalStorageBrowserProps {
  /** The documents loaded so far; `total` is how many there are, once the server has counted. */
  documents: LocalDocument[]
  total?: number
  hasMore: boolean
  loadingMore: boolean
  onShowMore: () => void
  onBack: () => void
  onUpload: () => void
  onViewDetails: (id: number) => void
  onDownload: (id: number, filename: string) => void
  onDelete: (id: number, filename: string) => void
}

const typeIcons: Record<string, any> = {
  pdf: FileText,
  docx: FileText,
  md: File,
  txt: File,
  xlsx: FileText,
  csv: FileText,
  json: File,
  xml: File
}

/** What an empty list says: a search covers only the documents loaded, so it says so while there are more. */
function emptyText(searching: boolean, loaded: number, hasMore: boolean): string {
  if (!searching) return 'No documents uploaded yet'
  return hasMore ? `No match in the ${loaded.toLocaleString()} documents shown so far` : 'No files match your search'
}

/** "Documents (1,942)"; without a number while it is not known how many there are (PRD-315 3.3). */
function listTitle(count: number | null): string {
  return count === null ? 'Documents' : `Documents (${count.toLocaleString()})`
}

export function LocalStorageBrowser({
  documents,
  total,
  hasMore,
  loadingMore,
  onShowMore,
  onBack,
  onUpload,
  onViewDetails,
  onDownload,
  onDelete
}: LocalStorageBrowserProps) {
  const [viewMode, setViewMode] = useViewMode('documents')
  const [searchTerm, setSearchTerm] = useState('')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  // PRD-158 S4: bulk team-assignment selection.
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set())
  const [bulkTeams, setBulkTeams] = useState<string[]>([])
  const bulkUpdate = useBulkUpdateTeamAccess()

  // PRD-158 S3: team filtering is promoted to the page header (server-side),
  // so this browser no longer filters by team client-side (which capped at the
  // ≤100 loaded docs). It receives the already-team-scoped document set.
  const filteredDocuments = documents.filter(doc => {
    const matchesSearch = doc.filename.toLowerCase().includes(searchTerm.toLowerCase())
    const matchesFilter =
      filterStatus === 'all' ||
      (doc.status || 'completed').toLowerCase() === filterStatus
    return matchesSearch && matchesFilter
  })

  const toggleSelect = (id: number) =>
    setSelectedIds(prev => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  const applyBulkTeams = async () => {
    if (selectedIds.size === 0) return
    try {
      await bulkUpdate.mutateAsync({ ids: Array.from(selectedIds), teamAccess: bulkTeams })
      setSelectedIds(new Set())
      setBulkTeams([])
    } catch {
      /* toast handled in the hook */
    }
  }

  const stats = {
    total: documents.length,
    processed: documents.filter(d => (d.status || 'completed').toLowerCase() === 'completed').length,
    chunks: documents.reduce((sum, d) => sum + (d.chunk_count || 0), 0),
    size: documents.reduce((sum, d) => sum + (d.file_size || 0), 0)
  }

  const formatSize = (bytes: number) => {
    if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024*1024*1024)).toFixed(1)}GB`
    if (bytes >= 1024 * 1024) return `${(bytes / (1024*1024)).toFixed(1)}MB`
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}KB`
    return `${bytes}B`
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <Button aria-label="Go back"
            variant="ghost"
            size="icon"
            onClick={onBack}
            className="hover:bg-secondary"
          >
            <ArrowLeft className="w-5 h-5" aria-hidden="true" />
          </Button>
          <div>
            <h2 className="text-2xl font-bold">Automatos Storage</h2>
            <p className="text-sm text-muted-foreground mt-1">
              Documents uploaded directly to Automatos
            </p>
          </div>
        </div>
      </div>

      {/* Search + Team Filter + View Toggle */}
      <div className="flex items-center gap-3">
        <div className="relative flex-1">
          <Search className="pointer-events-none z-10 absolute left-3 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <Input
            placeholder="Search files..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="pl-10 bg-secondary/50"
          />
        </div>
        <ViewToggle value={viewMode} onChange={setViewMode} />
      </div>

      {/* PRD-158 S4: bulk team assignment for the selected documents */}
      {selectedIds.size > 0 && (
        <div className="flex flex-wrap items-end gap-3 p-3 rounded-lg border border-border bg-secondary/30">
          <div className="flex-1 min-w-[220px]">
            <p className="text-xs text-muted-foreground mb-1">
              Set teams for {selectedIds.size} selected document{selectedIds.size > 1 ? 's' : ''}
              {' '}(empty = visible to all)
            </p>
            <TeamMultiSelect value={bulkTeams} onChange={setBulkTeams} />
          </div>
          <Button size="sm" disabled={bulkUpdate.isLoading} onClick={applyBulkTeams}>
            {bulkUpdate.isLoading ? 'Applying…' : 'Apply teams'}
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setSelectedIds(new Set())}>
            Clear
          </Button>
        </div>
      )}

      {/* Files List */}
      <Card className="glass-card">
        <CardHeader>
          <CardTitle className="text-lg flex items-center gap-2">
            <File className="w-5 h-5 text-warning" />
            {listTitle(searchTerm ? filteredDocuments.length : total ?? (hasMore ? null : filteredDocuments.length))}
          </CardTitle>
        </CardHeader>
        <CardContent>
          {filteredDocuments.length === 0 ? (
            <div className="text-center py-12">
              <File className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
              <p className="text-muted-foreground">
                {emptyText(searchTerm !== '', documents.length, hasMore)}
              </p>
              {!searchTerm && (
                <Button onClick={onUpload} className="mt-4">
                  <Upload className="w-4 h-4 mr-2" />
                  Upload Your First Document
                </Button>
              )}
            </div>
          ) : viewMode === 'list' ? (
            <div className="space-y-2">
              <AnimatePresence>
                {filteredDocuments.map((doc, index) => {
                  const fileType = (doc.file_type || 'unknown').toLowerCase()
                  const TypeIcon = typeIcons[fileType] || File
                  const status = (doc.status || 'completed').toLowerCase()

                  return (
                    <motion.div
                      key={doc.id}
                      initial={{ opacity: 0, y: 20 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -20 }}
                      transition={{ duration: 0.3, delay: index * 0.05 }}
                      className="flex items-center justify-between p-4 rounded-lg bg-secondary/30 hover:bg-secondary/50 transition-colors"
                    >
                      <div className="flex items-center gap-3 flex-1 min-w-0">
                        <Checkbox
                          checked={selectedIds.has(doc.id)}
                          onCheckedChange={() => toggleSelect(doc.id)}
                        />
                        <TypeIcon className="w-5 h-5 text-warning shrink-0" />
                        <div className="flex-1 min-w-0">
                          <p className="font-medium truncate">{doc.filename}</p>
                          <div className="flex items-center gap-4 text-xs text-muted-foreground mt-1">
                            <span>{doc.file_type?.toUpperCase()}</span>
                            {doc.file_size && <span>{formatSize(doc.file_size)}</span>}
                            {doc.upload_date && (
                              <span>{new Date(doc.upload_date).toLocaleDateString()}</span>
                            )}
                          </div>
                          {doc.team_access && doc.team_access.length > 0 && (
                            <div className="flex flex-wrap gap-1 mt-1">
                              {doc.team_access.map(team => (
                                <Badge key={team} variant="outline" className="text-[10px] px-1.5 py-0 h-4">
                                  {team}
                                </Badge>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                      <div className="flex items-center gap-3">
                        <Badge
                          variant={status === 'completed' ? 'outline' : 'secondary'}
                          className={`text-xs ${
                            status === 'completed'
                              ? 'bg-success/10 text-success border-success/20'
                              : ''
                          }`}
                        >
                          {status === 'completed' ? (
                            <CheckCircle className="w-3 h-3 mr-1" />
                          ) : (
                            <Clock className="w-3 h-3 mr-1" />
                          )}
                          {doc.chunk_count || 0} chunks
                        </Badge>
                        {doc.partial && (
                          <Badge variant="outline" className="text-xs bg-warning/10 text-warning border-warning/20" title={PARTIAL_HINT}>
                            Partial — {doc.kept_pct}% kept
                          </Badge>
                        )}

                        <DropdownMenu>
                          <DropdownMenuTrigger asChild>
                            <Button aria-label="Document actions" variant="ghost" size="icon" className="h-8 w-8">
                              <MoreVertical className="w-4 h-4" aria-hidden="true" />
                            </Button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end">
                            <DropdownMenuItem onClick={() => onViewDetails(doc.id)}>
                              <Eye className="w-4 h-4 mr-2" />
                              View Details
                            </DropdownMenuItem>
                            <DropdownMenuItem onClick={() => onDownload(doc.id, doc.filename)}>
                              <Download className="w-4 h-4 mr-2" />
                              Download
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              className="text-destructive"
                              onClick={() => onDelete(doc.id, doc.filename)}
                            >
                              <Trash2 className="w-4 h-4 mr-2" />
                              Delete
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                      </div>
                    </motion.div>
                  )
                })}
              </AnimatePresence>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
              <AnimatePresence>
                {filteredDocuments.map((doc, index) => {
                  const fileType = (doc.file_type || 'unknown').toLowerCase()
                  const TypeIcon = typeIcons[fileType] || File
                  const status = (doc.status || 'completed').toLowerCase()

                  return (
                    <motion.div
                      key={doc.id}
                      initial={{ opacity: 0, y: 20 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -20 }}
                      transition={{ duration: 0.3, delay: index * 0.05 }}
                      className="glass-card p-4 card-glow hover:border-primary/20 transition-all duration-300 cursor-pointer"
                      onClick={() => onViewDetails(doc.id)}
                    >
                      <div className="flex items-start justify-between mb-3">
                        <div className="flex items-center gap-2">
                          <Checkbox
                            checked={selectedIds.has(doc.id)}
                            onCheckedChange={() => toggleSelect(doc.id)}
                            onClick={(e) => e.stopPropagation()}
                          />
                          <TypeIcon className="w-8 h-8 text-warning" />
                        </div>
                        <DropdownMenu>
                          <DropdownMenuTrigger asChild>
                            <Button aria-label="Document actions" variant="ghost" size="icon" className="h-7 w-7" onClick={(e) => e.stopPropagation()}>
                              <MoreVertical className="w-4 h-4" aria-hidden="true" />
                            </Button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end">
                            <DropdownMenuItem onClick={() => onViewDetails(doc.id)}>
                              <Eye className="w-4 h-4 mr-2" />
                              View Details
                            </DropdownMenuItem>
                            <DropdownMenuItem onClick={() => onDownload(doc.id, doc.filename)}>
                              <Download className="w-4 h-4 mr-2" />
                              Download
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              className="text-destructive"
                              onClick={() => onDelete(doc.id, doc.filename)}
                            >
                              <Trash2 className="w-4 h-4 mr-2" />
                              Delete
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                      </div>
                      <p className="font-semibold text-sm truncate mb-1">{doc.filename}</p>
                      <div className="flex items-center gap-2 text-xs text-muted-foreground mb-2">
                        <span>{doc.file_type?.toUpperCase()}</span>
                        {doc.file_size && (
                          <>
                            <span>&middot;</span>
                            <span>{formatSize(doc.file_size)}</span>
                          </>
                        )}
                      </div>
                      {doc.team_access && doc.team_access.length > 0 && (
                        <div className="flex flex-wrap gap-1 mb-2">
                          {doc.team_access.map(team => (
                            <Badge key={team} variant="outline" className="text-[10px] px-1.5 py-0 h-4">
                              {team}
                            </Badge>
                          ))}
                        </div>
                      )}
                      <div className="flex items-center justify-between">
                        <Badge
                          variant={status === 'completed' ? 'outline' : 'secondary'}
                          className={`text-[10px] ${
                            status === 'completed'
                              ? 'bg-success/10 text-success border-success/20'
                              : ''
                          }`}
                        >
                          {status === 'completed' ? (
                            <CheckCircle className="w-2.5 h-2.5 mr-0.5" />
                          ) : (
                            <Clock className="w-2.5 h-2.5 mr-0.5" />
                          )}
                          {doc.chunk_count || 0} chunks
                        </Badge>
                        {doc.partial && (
                          <Badge variant="outline" className="text-[10px] bg-warning/10 text-warning border-warning/20" title={PARTIAL_HINT}>
                            Partial — {doc.kept_pct}% kept
                          </Badge>
                        )}
                        {doc.upload_date && (
                          <span className="text-[10px] text-muted-foreground">
                            {new Date(doc.upload_date).toLocaleDateString()}
                          </span>
                        )}
                      </div>
                    </motion.div>
                  )
                })}
              </AnimatePresence>
            </div>
          )}
          <ListEnd shown={documents.length} total={total} filtered={searchTerm !== ''} hasMore={hasMore} busy={loadingMore} onMore={onShowMore} />
        </CardContent>
      </Card>
    </div>
  )
}
