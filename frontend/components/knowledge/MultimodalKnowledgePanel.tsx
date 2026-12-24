'use client'

import { useState, useEffect, useRef } from 'react'
import { toast } from 'sonner'
import { motion } from 'framer-motion'
import { 
  FileText, 
  Table2, 
  Image as ImageIcon, 
  Calculator,
  Network,
  Database,
  Code2,
  Brain,
  Search,
  Filter,
  Eye,
  Trash2,
  MoreVertical,
  ChevronRight,
  Loader2
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { 
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { FigureLine } from '@/components/shared/figure-line'
import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { apiClient } from '@/lib/api-client'
import { extractedFigures } from './section-figures'

// The delete takes the extracted copy, not the document's own text (api/knowledge_item_rows.py).
const WHAT_A_DELETE_DOES =
  'It is removed from this list. The document it was found in stays, and agents can still read that document. Processing the document again brings the item back.'

// Knowledge type icons
const knowledgeTypeIcons = {
  document: FileText,
  codegraph: Code2,
  table: Table2,
  image: ImageIcon,
  formula: Calculator,
  diagram: Network,
  knowledge_graph: Brain,
  memory: Database
}

const knowledgeTypeColors = {
  document: 'text-info bg-info/10 border-info/20',
  codegraph: 'text-agent bg-agent/10 border-agent/20',
  table: 'text-success bg-success/10 border-success/20',
  image: 'text-warning bg-warning/10 border-warning/20',
  formula: 'text-pink-400 bg-pink-500/10 border-pink-500/20',
  diagram: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20',
  knowledge_graph: 'text-violet-400 bg-violet-500/10 border-violet-500/20',
  memory: 'text-warning bg-warning/10 border-warning/20'
}

interface KnowledgeType {
  type_name: string
  display_name: string
  description: string
  icon: string
  count: number
  supports_search: boolean
  supports_relationships: boolean
}

interface KnowledgeItem {
  id: number
  kb_type: string  // 'formula', 'table', or 'image'
  title: string
  content_snippet?: string
  relevance_score?: number
  quality_score?: number
  created_at: string
}

/** How long the person has stopped typing before the server is asked. */
export const ITEM_SEARCH_DELAY_MS = 300

/** The kinds the panel always offers; the server's own list, which can be empty or unread, adds to them. */
const EXTRACTED_TYPES: ReadonlyArray<readonly [value: string, label: string]> = [
  ['table', 'Tables'],
  ['image', 'Images'],
  ['formula', 'Formulas'],
  ['diagram', 'Diagrams'],
]

/** Every kind once, by the name the server gives it where it has one (PRD-315 4.12: one filter, no row of tabs). */
export function typeChoices(served: ReadonlyArray<Pick<KnowledgeType, 'type_name' | 'display_name'>>): Array<{ value: string; label: string }> {
  const names = new Map<string, string>([
    ...EXTRACTED_TYPES,
    ...served
      .filter(({ type_name }) => Boolean(type_name))
      .map(({ type_name, display_name }): [string, string] => [type_name, display_name || type_name.charAt(0).toUpperCase() + type_name.slice(1)]),
  ])
  return Array.from(names, ([value, label]) => ({ value, label }))
}

interface KnowledgeStats {
  total_items: number
  by_type: Record<string, number>
  recent_uploads: number
  storage_used_mb: number
}

/** The start of what was extracted. A table's is its markdown, whose lines are kept; a formula's may be its title again. */
function ItemSnippet({ item }: { readonly item: KnowledgeItem }) {
  if (!item.content_snippet || item.content_snippet === item.title) return null
  if (item.kb_type === 'table') {
    return (
      <pre className="bg-secondary/30 rounded p-2 mb-3 max-h-20 overflow-hidden text-xs font-mono">
        {item.content_snippet}
      </pre>
    )
  }
  return <p className="text-sm text-muted-foreground line-clamp-2 mb-3">{item.content_snippet}</p>
}

export function MultimodalKnowledgePanel() {
  const [activeType, setActiveType] = useState<string>('all')
  const [searchQuery, setSearchQuery] = useState('')
  const searchTerm = useDebouncedValue(searchQuery.trim(), ITEM_SEARCH_DELAY_MS)
  /** Counts the reads of the list, so an older answer cannot replace a newer one. */
  const lastRead = useRef(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  
  // Data state
  const [knowledgeTypes, setKnowledgeTypes] = useState<KnowledgeType[]>([])
  const [knowledgeItems, setKnowledgeItems] = useState<KnowledgeItem[]>([])
  const [stats, setStats] = useState<KnowledgeStats | null>(null)
  const [selectedItem, setSelectedItem] = useState<KnowledgeItem | null>(null)
  const [deleting, setDeleting] = useState<KnowledgeItem | null>(null)

  // Load knowledge types on mount
  useEffect(() => {
    loadKnowledgeTypes()
    loadStats()
  }, [])

  // Load items when the type filter or the search changes
  useEffect(() => {
    loadKnowledgeItems()
  }, [activeType, searchTerm])

  const loadKnowledgeTypes = async () => {
    try {
      setLoading(true)
      setError(null)
      const response = await apiClient.request('/api/knowledge/types')
      console.log('Knowledge types response:', response)
      
      // Handle both array and object responses
      const typesArray = Array.isArray(response) ? response : (response?.types || [])
      setKnowledgeTypes(typesArray)
    } catch (e: any) {
      console.error('Error loading knowledge types:', e)
      setError(e?.message || 'Failed to load knowledge types')
      setKnowledgeTypes([]) // Set empty array on error
    } finally {
      setLoading(false)
    }
  }

  const loadKnowledgeItems = async () => {
    lastRead.current += 1
    const read = lastRead.current
    try {
      setLoading(true)
      setError(null)
      
      // Build search request body - query is REQUIRED by backend
      const searchRequest: any = {
        query: searchTerm || '*', // Use wildcard for "all"
        limit: 50,
        use_semantic: true,
        use_fulltext: true,
        min_quality: 0.0
      }
      
      // kb_types is an ARRAY (plural)
      if (activeType && activeType !== 'all') {
        searchRequest.kb_types = [activeType]
      }

      console.log('Searching knowledge with request:', searchRequest)

      const response = await apiClient.request('/api/knowledge/search', {
        method: 'POST',
        body: JSON.stringify(searchRequest),
        headers: {
          'Content-Type': 'application/json'
        }
      })
      
      if (read !== lastRead.current) return
      console.log('Knowledge search response:', response)
      
      // Response should have results array
      const items = response?.results || response || []
      setKnowledgeItems(Array.isArray(items) ? items : [])
    } catch (e: any) {
      if (read !== lastRead.current) return
      console.error('Error loading knowledge items:', e)
      setError(e?.message || 'Failed to load knowledge items')
      setKnowledgeItems([]) // Set empty array on error
    } finally {
      if (read === lastRead.current) setLoading(false)
    }
  }

  const loadStats = async () => {
    try {
      const response = await apiClient.request('/api/knowledge/stats')
      console.log('Knowledge stats response:', response)
      
      // Transform array format to object format for easier access
      if (response && response.by_type && Array.isArray(response.by_type)) {
        const byTypeObj: Record<string, number> = {}
        response.by_type.forEach((item: any) => {
          byTypeObj[item.type] = item.count
        })
        
        setStats({
          total_items: response.totals?.total_items || 0,
          by_type: byTypeObj,
          recent_uploads: 0,
          storage_used_mb: 0
        })
      } else {
        setStats(response || null)
      }
    } catch (e: any) {
      console.error('Error loading stats:', e)
      setStats(null)
    }
  }

  const getTypeIcon = (typeName: string) => {
    const IconComponent = knowledgeTypeIcons[typeName as keyof typeof knowledgeTypeIcons] || FileText
    return IconComponent
  }

  const getTypeColor = (typeName: string) => {
    return knowledgeTypeColors[typeName as keyof typeof knowledgeTypeColors] || 'text-muted-foreground bg-secondary/50 border-border/30'
  }

  const handleViewItem = async (item: KnowledgeItem) => {
    try {
      // Fetch full details from the backend
      const details = await apiClient.request(`/api/knowledge/items/${item.id}?type=${item.kb_type}`)
      console.log('Item details:', details)
      setSelectedItem(details)
    } catch (e: any) {
      console.error('Error fetching item details:', e)
      toast.error(`${item.title} did not open`, { description: e?.message || 'Try again in a moment.' })
    }
  }

  // Once the question is answered (PRD-315 8.5). A refusal is said, then keeps the question open.
  const handleDeleteItem = async (item: KnowledgeItem) => {
    try {
      await apiClient.request(`/api/knowledge/items/${item.id}?type=${item.kb_type}`, { method: 'DELETE' })
    } catch (e: any) {
      toast.error(`${item.title} was not deleted`, { description: e?.message || 'Try again in a moment.' })
      throw e
    }
    await loadKnowledgeItems()
    await loadStats()
  }

  return (
    <div className="space-y-6">
      {deleting && (
        <DeleteConfirmation
          open
          onOpenChange={(next) => !next && setDeleting(null)}
          title={`Delete ${deleting.title}?`}
          description={WHAT_A_DELETE_DOES}
          onConfirm={() => handleDeleteItem(deleting)}
        />
      )}
      {stats && <FigureLine label="Extracted from your documents, by kind" figures={extractedFigures(stats)} />}

      {/* Error Display */}
      {error && (
        <div className="bg-destructive/10 border border-destructive/30 rounded-lg p-4">
          <p className="text-sm text-destructive">{error}</p>
        </div>
      )}

      {/* Filters and Search */}
      <div className="flex flex-col sm:flex-row gap-4">
        <div className="relative flex-1">
          <Search className="pointer-events-none z-10 absolute left-3 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <Input
            placeholder="Search knowledge items..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="pl-10 bg-secondary/50 border-secondary focus:border-primary/50"
          />
        </div>
        
        <Select value={activeType} onValueChange={setActiveType}>
          <SelectTrigger aria-label="Filter knowledge by type" className="w-48">
            <SelectValue placeholder="All Types" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All Types</SelectItem>
            {typeChoices(knowledgeTypes).map(({ value, label }) => (
              <SelectItem key={value} value={value}>{label}</SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      <section aria-label="Extracted from your documents">
        {/* Content Grid */}
        <div className="min-h-[400px]">
          {loading ? (
            <div className="flex items-center justify-center py-12">
              <div className="text-center">
                <Loader2 className="w-8 h-8 animate-spin text-primary mx-auto mb-4" />
                <p className="text-muted-foreground">Loading knowledge items...</p>
              </div>
            </div>
          ) : knowledgeItems.length === 0 ? (
            <Card className="glass-card">
              <CardContent className="p-12 text-center">
                <Database className="w-16 h-16 mx-auto text-muted-foreground mb-4" />
                <h3 className="text-lg font-semibold mb-2">No knowledge items found</h3>
                <p className="text-muted-foreground mb-4">
                  {searchQuery 
                    ? 'Try adjusting your search query'
                    : activeType && activeType !== 'all'
                    ? `Upload documents to extract ${activeType}s`
                    : 'Upload documents to extract multimodal knowledge'
                  }
                </p>
              </CardContent>
            </Card>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {knowledgeItems.map((item, index) => {
                const TypeIcon = getTypeIcon(item.kb_type)
                const typeColor = getTypeColor(item.kb_type)
                
                return (
                  <motion.div
                    key={`${item.kb_type}-${item.id}`}
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3, delay: index * 0.05 }}
                  >
                    <Card className="glass-card card-glow hover:border-primary/50 transition-all cursor-pointer">
                      <CardHeader className="pb-3">
                        <div className="flex items-start justify-between">
                          <div className="flex items-center space-x-3">
                            <div className={`w-10 h-10 rounded-lg bg-secondary/50 flex items-center justify-center ${typeColor}`}>
                              <TypeIcon className="w-5 h-5" />
                            </div>
                            <div className="flex-1 min-w-0">
                              <CardTitle className="text-base line-clamp-1">{item.title}</CardTitle>
                              <Badge variant="outline" className={`mt-1 ${typeColor}`}>
                                {item.kb_type}
                              </Badge>
                            </div>
                          </div>

                          <DropdownMenu>
                            <DropdownMenuTrigger asChild>
                              <Button aria-label="Knowledge item actions" variant="ghost" size="icon" className="h-8 w-8">
                                <MoreVertical className="w-4 h-4" aria-hidden="true" />
                              </Button>
                            </DropdownMenuTrigger>
                            <DropdownMenuContent align="end">
                              <DropdownMenuItem onClick={() => handleViewItem(item)}>
                                <Eye className="w-4 h-4 mr-2" />
                                View Details
                              </DropdownMenuItem>
                              <DropdownMenuItem 
                                className="text-destructive"
                                onClick={() => setDeleting(item)}
                              >
                                <Trash2 className="w-4 h-4 mr-2" />
                                Delete
                              </DropdownMenuItem>
                            </DropdownMenuContent>
                          </DropdownMenu>
                        </div>
                      </CardHeader>

                      <CardContent onClick={() => handleViewItem(item)}>
                        <ItemSnippet item={item} />

                        {/* Metadata */}
                        <div className="flex items-center justify-between text-xs text-muted-foreground">
                          <span>
                            {new Date(item.created_at).toLocaleDateString()}
                          </span>
                        </div>
                      </CardContent>
                    </Card>
                  </motion.div>
                )
              })}
            </div>
          )}
        </div>
      </section>

      {/* Details Modal */}
      {selectedItem && (
        <div className="fixed inset-0 flex items-center justify-center z-50">
          <button
            type="button"
            tabIndex={-1}
            aria-label="Close details modal"
            className="fixed inset-0 bg-black/50 cursor-default"
            onClick={() => setSelectedItem(null)}
          />
          <Card className="relative z-10 glass-card max-w-4xl max-h-[80vh] overflow-auto m-4">
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="flex items-center space-x-2">
                  {selectedItem.kb_type === 'formula' && <Calculator className="w-5 h-5 text-pink-400" />}
                  {selectedItem.kb_type === 'table' && <Table2 className="w-5 h-5 text-success" />}
                  {selectedItem.kb_type === 'image' && <ImageIcon className="w-5 h-5 text-warning" />}
                  <span>{selectedItem.kb_type === 'formula' ? 'Formula' : selectedItem.kb_type === 'table' ? 'Table' : 'Image'} Details</span>
                </CardTitle>
                <Button variant="ghost" size="sm" onClick={() => setSelectedItem(null)}>
                  ✕
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Formula Details */}
              {selectedItem.kb_type === 'formula' && (
                <>
                  {selectedItem.latex && (
                    <div>
                      <h3 className="text-sm font-medium text-muted-foreground mb-2">LaTeX</h3>
                      <div className="bg-secondary/30 p-4 rounded-lg font-mono text-sm">
                        {selectedItem.latex}
                      </div>
                    </div>
                  )}
                  {selectedItem.ascii_math && (
                    <div>
                      <h3 className="text-sm font-medium text-muted-foreground mb-2">ASCII Math</h3>
                      <div className="bg-secondary/30 p-4 rounded-lg text-sm">
                        {selectedItem.ascii_math}
                      </div>
                    </div>
                  )}
                </>
              )}

              {/* Table Details */}
              {selectedItem.kb_type === 'table' && (
                <>
                  {selectedItem.markdown && (
                    <div>
                      <h3 className="text-sm font-medium text-muted-foreground mb-2">
                        Table ({selectedItem.row_count} rows × {selectedItem.column_count} columns)
                      </h3>
                      <div className="bg-secondary/30 p-4 rounded-lg overflow-auto max-h-96">
                        {(() => {
                          const markdown = selectedItem.markdown
                          const lines = markdown.split('\n').filter(line => line.trim())
                          
                          // Parse markdown table format
                          if (lines.length >= 2 && lines[0].includes('|')) {
                            // Extract headers (first line)
                            const headerLine = lines[0]
                            const headers = headerLine.split('|')
                              .map(h => h.trim())
                              .filter(h => h && h !== '')
                            
                            // Skip separator line (second line with |---|---|)
                            // Extract data rows (lines after separator)
                            const dataLines = lines.slice(2)
                            const rows = dataLines
                              .filter(line => line.includes('|'))
                              .map(line => 
                                line.split('|')
                                  .map(cell => cell.trim())
                                  .filter(cell => cell !== '')
                              )
                            
                            return (
                              <div className="overflow-y-auto max-h-80">
                                <table className="w-full text-sm border-collapse">
                                  <thead>
                                    <tr className="border-b border-border">
                                      {headers.map((header, i) => (
                                        <th key={i} className="text-left p-3 font-medium bg-secondary/50 text-gray-200">{header}</th>
                                      ))}
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {rows.map((row, i) => (
                                      <tr key={i} className="border-b border-border hover:bg-secondary/30">
                                        {row.map((cell, j) => (
                                          <td key={j} className="p-3 text-foreground/90">{cell}</td>
                                        ))}
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            )
                          }
                          
                          // Fallback: treat as single column data
                          return (
                            <div className="overflow-y-auto max-h-80">
                              <table className="w-full text-sm border-collapse">
                                <thead>
                                  <tr className="border-b border-border">
                                    <th className="text-left p-3 font-medium bg-secondary/50 text-gray-200">Data</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {lines.map((line, i) => (
                                    <tr key={i} className="border-b border-border hover:bg-secondary/30">
                                      <td className="p-3 text-foreground/90">{line}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )
                        })()}
                      </div>
                    </div>
                  )}
                </>
              )}

              {/* Image Details */}
              {selectedItem.kb_type === 'image' && (
                <>
                  <div className="grid grid-cols-2 gap-4 text-sm">
                    {selectedItem.width && <div><span className="text-muted-foreground">Width:</span> {selectedItem.width}px</div>}
                    {selectedItem.height && <div><span className="text-muted-foreground">Height:</span> {selectedItem.height}px</div>}
                    {selectedItem.format && <div><span className="text-muted-foreground">Format:</span> {selectedItem.format}</div>}
                  </div>
                  {selectedItem.description && (
                    <div>
                      <h3 className="text-sm font-medium text-muted-foreground mb-2">Description</h3>
                      <p className="text-sm">{selectedItem.description}</p>
                    </div>
                  )}
                  {selectedItem.detected_text && (
                    <div>
                      <h3 className="text-sm font-medium text-muted-foreground mb-2">Detected Text</h3>
                      <div className="bg-secondary/30 p-4 rounded-lg text-sm">
                        {selectedItem.detected_text}
                      </div>
                    </div>
                  )}
                </>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}

