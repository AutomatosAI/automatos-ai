
'use client'

import * as React from 'react'
import { useState, useEffect } from 'react'
import {
  FileText,
  AlertTriangle,
  Info,
  Download,
  Eye,
  Trash2
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Separator } from '@/components/ui/separator'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { apiClient } from '@/lib/api-client'
import { formatFileSize } from '@/lib/utils'
import { TeamMultiSelect } from './team-multi-select'
import { useUpdateDocumentTeamAccess } from '@/hooks/use-teams'

interface DocumentDetailsModalProps {
  documentId: number | null
  open: boolean
  onClose: () => void
  onDownload?: (documentId: number, filename: string) => void
  onDelete?: (documentId: number, filename: string) => void
}

interface DocumentDetails {
  id: number
  filename: string
  original_filename?: string
  file_type?: string
  file_size?: number
  status?: string
  chunk_count?: number
  team_access?: string[] | null
  upload_date?: string
  processed_date?: string | null
  // F086: how much of the file's text the knowledge base holds
  kept_pct?: number
  partial?: boolean
}

const statusStyles: Record<string, string> = {
  completed: 'bg-green-500/10 text-green-400 border-green-500/20',
  processed: 'bg-green-500/10 text-green-400 border-green-500/20',
  processing: 'bg-yellow-500/10 text-yellow-400 border-yellow-500/20',
  failed: 'bg-red-500/10 text-red-400 border-red-500/20',
  pending: 'bg-gray-500/10 text-gray-400 border-gray-500/20',
  partial: 'bg-yellow-500/10 text-yellow-400 border-yellow-500/20'
}

export function DocumentDetailsModal({ 
  documentId, 
  open, 
  onClose, 
  onDownload, 
  onDelete 
}: DocumentDetailsModalProps) {
  const [document, setDocument] = useState<DocumentDetails | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeTab, setActiveTab] = useState('overview')
  // PRD-158 S4: editable team_access for this document.
  const [teamAccess, setTeamAccess] = useState<string[]>([])
  const updateTeams = useUpdateDocumentTeamAccess()

  useEffect(() => {
    if (open && documentId) {
      loadDocumentDetails()
    }
  }, [open, documentId])

  const loadDocumentDetails = async () => {
    if (!documentId) return
    
    setLoading(true)
    setError(null)
    
    try {
      const details = await apiClient.request<DocumentDetails>(`/api/documents/${documentId}`)
      setDocument(details)
      setTeamAccess(details.team_access || [])
    } catch (err) {
      console.error('Error loading document details:', err)
      setError(err instanceof Error ? err?.message : 'Failed to load document details')
    } finally {
      setLoading(false)
    }
  }

  const formatDate = (dateString?: string | null) => {
    if (!dateString) return 'N/A'
    return new Date(dateString).toLocaleString()
  }

  const handleDownload = () => {
    if (document && onDownload) {
      onDownload(document.id, document.filename)
    }
  }

  const handleDelete = () => {
    if (document && onDelete) {
      onDelete(document.id, document.filename)
      onClose()
    }
  }

  if (!open || !documentId) return null

  // A save replaces the document's teams, so it needs to have been told them: none told is not the same as none.
  const teamsKnown = Array.isArray(document?.team_access)

  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent size="lg">
        <DialogHeader>
          <DialogTitle className="flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <FileText className="w-6 h-6 text-primary" />
              <span>Document Details</span>
            </div>
            {document && (
              <div className="flex items-center space-x-2 mr-8">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleDownload}
                  className="hover:border-blue-500/50"
                >
                  <Download className="w-4 h-4 mr-2" />
                  Download
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleDelete}
                  className="hover:border-red-500/50 text-red-400"
                >
                  <Trash2 className="w-4 h-4 mr-2" />
                  Delete
                </Button>
              </div>
            )}
          </DialogTitle>
        </DialogHeader>

        <div className="overflow-y-auto">
            {loading && (
              <div className="flex items-center justify-center py-12">
                <div className="text-center">
                  <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary mx-auto mb-4"></div>
                  <p className="text-muted-foreground">Loading document details...</p>
                </div>
              </div>
            )}

            {error && (
              <div className="flex items-center justify-center py-12">
                <div className="text-center">
                  <AlertTriangle className="h-8 w-8 text-red-400 mx-auto mb-4" />
                  <p className="text-red-400 mb-4">Error: {error}</p>
                  <Button onClick={loadDocumentDetails} variant="outline">
                    Try Again
                  </Button>
                </div>
              </div>
            )}

            {document && (
              <Tabs value={activeTab} onValueChange={setActiveTab} className="p-6">
                <TabsList className="grid w-full grid-cols-2 bg-secondary/50">
                  <TabsTrigger value="overview" className="flex items-center space-x-2">
                    <Info className="w-4 h-4" />
                    <span>Overview</span>
                  </TabsTrigger>
                  <TabsTrigger value="activity" className="flex items-center space-x-2">
                    <Eye className="w-4 h-4" />
                    <span>Activity</span>
                  </TabsTrigger>
                </TabsList>

                <TabsContent value="overview" className="space-y-6 mt-6">
                  {/* Basic Information */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <Card className="bg-secondary/30 border-border/30">
                      <CardHeader>
                        <CardTitle className="text-base">File Information</CardTitle>
                      </CardHeader>
                      <CardContent className="space-y-4">
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Filename</p>
                          <p className="font-semibold">{document?.filename}</p>
                        </div>
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Type</p>
                          <Badge variant="outline">{document?.file_type?.toUpperCase() || 'Unknown'}</Badge>
                        </div>
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Size</p>
                          <p className="font-semibold">{formatFileSize(document.file_size ?? 0)}</p>
                        </div>
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Status</p>
                          <Badge className={statusStyles[document?.partial ? 'partial' : (document?.status || 'completed').toLowerCase()]}>
                            {document?.partial ? `partial — ${document?.kept_pct}% kept` : (document?.status || 'completed')}
                          </Badge>
                          {document?.partial && (
                            <p className="text-xs text-muted-foreground mt-1">
                              Part of this file&apos;s text did not make it into the knowledge base — agents cannot find what is missing. Upload the file again to index it in full, then remove this copy.
                            </p>
                          )}
                        </div>
                      </CardContent>
                    </Card>

                    <Card className="bg-secondary/30 border-border/30">
                      <CardHeader>
                        <CardTitle className="text-base">Processing Info</CardTitle>
                      </CardHeader>
                      <CardContent className="space-y-4">
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Upload Date</p>
                          <p className="font-semibold">{formatDate(document?.upload_date)}</p>
                        </div>
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Processed Date</p>
                          <p className="font-semibold">{formatDate(document?.processed_date)}</p>
                        </div>
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Vector Chunks</p>
                          <p className="font-semibold">{document?.chunk_count ?? 0}</p>
                        </div>
                        <div>
                          <p className="text-sm font-medium text-muted-foreground">Document ID</p>
                          <p className="font-semibold text-warning">#{document?.id}</p>
                        </div>
                      </CardContent>
                    </Card>
                  </div>

                  {/* PRD-158 S4: team management after upload */}
                  <Card>
                    <CardHeader>
                      <CardTitle className="text-base">Team Access</CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-3">
                      <p className="text-sm text-muted-foreground">
                        {teamsKnown
                          ? 'Restrict this document to specific teams. Empty = visible to all teams.'
                          : 'The teams of this document could not be read, so they cannot be changed here.'}
                      </p>
                      <TeamMultiSelect value={teamAccess} onChange={setTeamAccess} disabled={!teamsKnown} />
                      <div className="flex justify-end">
                        <Button
                          size="sm"
                          disabled={updateTeams.isLoading || !documentId || !teamsKnown}
                          onClick={() => documentId && updateTeams.mutate({ id: documentId, teamAccess })}
                        >
                          {updateTeams.isLoading ? 'Saving…' : 'Save teams'}
                        </Button>
                      </div>
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="activity" className="space-y-6 mt-6">
                  {/* File System Info */}
                  <Card className="bg-secondary/30 border-border/30">
                    <CardHeader>
                      <CardTitle className="text-base">System Information</CardTitle>
                    </CardHeader>
                    <CardContent>
                      <div className="space-y-3">
                        <div className="flex justify-between items-center">
                          <span className="text-sm text-muted-foreground">Document ID</span>
                          <span className="font-mono text-sm">{document?.id}</span>
                        </div>
                        <Separator />
                        <div className="flex justify-between items-center">
                          <span className="text-sm text-muted-foreground">Original Filename</span>
                          <span className="font-mono text-sm">{document?.original_filename || document?.filename}</span>
                        </div>
                        <Separator />
                        <div className="flex justify-between items-center">
                          <span className="text-sm text-muted-foreground">File Size (bytes)</span>
                          <span className="font-mono text-sm">{document?.file_size?.toLocaleString()}</span>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </TabsContent>
              </Tabs>
            )}
        </div>
      </DialogContent>
    </Dialog>
  )
}
