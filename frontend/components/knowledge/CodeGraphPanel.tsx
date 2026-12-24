'use client'

import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Badge } from '@/components/ui/badge'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { FigureLine } from '@/components/shared/figure-line'
import { useWorkspace } from '@/hooks/use-workspace'
import { apiClient } from "@/lib/api-client"
import { AddProjectDialog } from './add-project-dialog'
import { DeleteProjectQuestion } from './delete-questions'
import { CodeGraphVisualization } from './CodeGraphVisualization'
import { NoProjectsCard, type ProjectsRead } from './no-projects-card'
import { codeFigures } from './section-figures'
import { 
  Database, Search, GitBranch, Trash2, RotateCw,
  Activity, TrendingUp, Loader2, CheckCircle2, XCircle,
  FunctionSquare, FileSearch, Network
} from 'lucide-react'

interface Project {
  id: number
  name: string
  source_type: string
  source_url: string
  branch: string
  language: string
  total_files: number
  total_symbols: number
  total_relationships: number  // NEW: Show relationship count
  last_indexed: string
  index_duration_seconds: number
  status: string
}

interface SearchResult {
  id: number
  symbol_type: string
  name: string
  qualified_name: string
  file_path: string
  line_number: number
  signature: string
  docstring: string
  code_snippet: string
  similarity?: number
}

interface CodeGraphPanelProps {
  /** Whether the dialog that indexes a repository is open. The page's head opens it too (PRD-315 4.13). */
  readonly indexOpen: boolean
  readonly onIndexOpenChange: (open: boolean) => void
}

/**
 * The workspace's indexed repositories, and the search and questions over them. They are read once the workspace is
 * known. When the person switches workspace with the panel open, everything of the last one goes at once and the new
 * one's projects are read; an answer for the last one that comes late is dropped.
 */
export function CodeGraphPanel({ indexOpen, onIndexOpenChange }: CodeGraphPanelProps) {
  const { workspaceId, loading: workspaceLoading } = useWorkspace()
  const shownWorkspace = useRef(workspaceId)
  const [activeTab, setActiveTab] = useState('projects')
  const [projects, setProjects] = useState<Project[]>([])
  const [loading, setLoading] = useState(false)
  // Before the first answer there is nothing to say about how many projects there are.
  const [projectsRead, setProjectsRead] = useState<ProjectsRead>('reading')
  const [error, setError] = useState<string | null>(null)
  const [deleting, setDeleting] = useState<Project | null>(null)
  
  // Search state
  const [selectedProject, setSelectedProject] = useState<string>('')
  const [searchQuery, setSearchQuery] = useState('')
  const [searchMode, setSearchMode] = useState<'symbol' | 'semantic'>('symbol')
  const [searchResults, setSearchResults] = useState<SearchResult[]>([])
  const [searching, setSearching] = useState(false)
  const [searchTime, setSearchTime] = useState<number>(0)

  // PRD-62: Natural language code question state
  const [nlQuestion, setNlQuestion] = useState('')
  const [nlAnswer, setNlAnswer] = useState<{ answer: string; query_type: string; results: any[] } | null>(null)
  const [nlLoading, setNlLoading] = useState(false)

  /** Called when something is asked: the check it returns says whether that workspace is still the one on screen. */
  const askingForShown = () => {
    const askedFor = shownWorkspace.current
    return () => shownWorkspace.current === askedFor
  }

  const forgetWorkspace = () => {
    setProjects([])
    setSelectedProject('')
    setDeleting(null)
    setSearchQuery('')
    setSearchResults([])
    setSearching(false)
    setNlQuestion('')
    setNlAnswer(null)
    setNlLoading(false)
  }

  useEffect(() => {
    if (workspaceLoading) return
    if (shownWorkspace.current !== workspaceId) {
      shownWorkspace.current = workspaceId
      forgetWorkspace()
    }
    loadProjects()
  }, [workspaceId, workspaceLoading])

  // Poll for indexing progress — reload projects every 5s while any project is indexing
  useEffect(() => {
    const hasIndexing = projects.some(p => p.status === 'indexing')
    if (!hasIndexing) return

    const interval = setInterval(async () => {
      const stillShown = askingForShown()
      try {
        const data = await apiClient.codegraphListProjects()
        if (data && stillShown()) setProjects(data)
      } catch {
        // Silently ignore polling errors
      }
    }, 5000)

    return () => clearInterval(interval)
  }, [projects])

  const loadProjects = async () => {
    const stillShown = askingForShown()
    try {
      setLoading(true)
      setProjectsRead('reading')
      setError(null)
      const data = await apiClient.codegraphListProjects()
      if (!stillShown()) return
      setProjects(data || [])
      setProjectsRead('read')

      // Auto-select first project
      if (data && data.length > 0) setSelectedProject((selected) => selected || data[0].name)
    } catch (e: any) {
      if (!stillShown()) return
      setProjectsRead('failed')
      setError(e?.message || 'Failed to load projects')
      console.error('Error loading projects:', e)
    } finally {
      if (stillShown()) setLoading(false)
    }
  }

  const handleSearch = async () => {
    if (!selectedProject || !searchQuery) {
      setError('Please select a project and enter a search query')
      return
    }

    const stillShown = askingForShown()
    try {
      setSearching(true)
      setError(null)
      setSearchResults([])
      
      let data
      if (searchMode === 'symbol') {
        data = await apiClient.codegraphSearchSymbols({
          project: selectedProject,
          q: searchQuery,
          limit: 20
        })
      } else {
        data = await apiClient.codegraphSearchSemantic({
          project: selectedProject,
          q: searchQuery,
          limit: 20
        })
      }
      
      if (!stillShown()) return
      setSearchResults(data.results || [])
      setSearchTime(data.execution_time_ms || 0)
      
    } catch (e: any) {
      if (!stillShown()) return
      setError(e?.message || 'Search failed')
      console.error('Error searching:', e)
    } finally {
      if (stillShown()) setSearching(false)
    }
  }

  // PRD-62: Ask about code (natural language query)
  const handleAskCode = async () => {
    if (!nlQuestion.trim() || !selectedProject) return
    const proj = projects.find(p => p.name === selectedProject)
    if (!proj) return

    const stillShown = askingForShown()
    setNlLoading(true)
    setNlAnswer(null)
    try {
      const data = await apiClient.codegraphAskQuestion(proj.id, nlQuestion)
      if (stillShown()) setNlAnswer(data)
    } catch (e: any) {
      if (stillShown()) setError(e?.message || 'Code question failed')
    } finally {
      if (stillShown()) setNlLoading(false)
    }
  }

  // Once the question is answered (PRD-315 8.5). A refusal is said, then keeps the question open.
  const handleDeleteProject = async (project: Project) => {
    try {
      await apiClient.codegraphDeleteProject(project.id)
    } catch (e: any) {
      toast.error(`${project.name} was not deleted`, { description: e?.message || 'Try again in a moment.' })
      throw e
    }
    await loadProjects()
  }

  const handleReindex = async (projectId: number) => {
    const stillShown = askingForShown()
    try {
      setError(null)
      // Optimistically show indexing status immediately
      setProjects(prev => prev.map(p => p.id === projectId ? { ...p, status: 'indexing' } : p))
      await apiClient.codegraphReindexProject(projectId)
      // Polling useEffect will auto-refresh while status === 'indexing'
    } catch (e: any) {
      if (!stillShown()) return
      setError(e?.message || 'Failed to re-index project')
      console.error('Error re-indexing:', e)
      await loadProjects() // Reload to get real status on error
    }
  }

  const header = (
    <div>
      <h2 className="text-2xl font-bold">Code Graph</h2>
      <p className="text-muted-foreground">Repository indexing and code relationship analysis</p>
    </div>
  )
  const addProject = <AddProjectDialog open={indexOpen} onOpenChange={onIndexOpenChange} onIndexed={loadProjects} />

  if (projects.length === 0) {
    return (
      <div className="codegraph-panel space-y-6">
        {header}
        <NoProjectsCard read={projectsRead} error={error} onIndex={() => onIndexOpenChange(true)} onRetry={() => void loadProjects()} />
        {addProject}
      </div>
    )
  }

  return (
    <div className="codegraph-panel space-y-6">
      {header}

      <DeleteProjectQuestion target={deleting} onClose={() => setDeleting(null)} onDelete={handleDeleteProject} />
      <FigureLine label="Code graph figures" figures={codeFigures(projects)} />

      {/* Error Display */}
      {error && (
        <div className="bg-destructive/10 border border-destructive/30 rounded-lg p-4">
          <div className="flex items-center space-x-2">
            <XCircle className="w-5 h-5 text-destructive" />
            <span className="text-sm text-destructive">{error}</span>
          </div>
        </div>
      )}

      {/* Main Tabs */}
      <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-6">
        <TabsList className="grid w-full grid-cols-3">
          <TabsTrigger value="projects">
            <Database className="w-4 h-4 mr-2" />
            Projects
          </TabsTrigger>
          <TabsTrigger value="search">
            <Search className="w-4 h-4 mr-2" />
            Search
          </TabsTrigger>
          <TabsTrigger value="visualization">
            <Network className="w-4 h-4 mr-2" />
            Visualization
          </TabsTrigger>
        </TabsList>

        {/* Projects Tab */}
        <TabsContent value="projects" className="space-y-4">
          <h3 className="text-lg font-semibold">Your Projects</h3>

          {loading && (
            <div className="flex items-center justify-center py-12">
              <Loader2 className="w-6 h-6 animate-spin text-primary" />
              <span className="ml-2 text-sm text-muted-foreground">Loading projects...</span>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {projects.map(project => (
              <Card key={project.id} className="glass-card hover:border-primary/50 transition-all">
                <CardHeader>
                  <div className="flex items-start justify-between">
                    <div className="flex-1">
                      <CardTitle className="text-lg">{project.name}</CardTitle>
                      <div className="flex items-center space-x-2 text-xs text-muted-foreground mt-1">
                        <GitBranch className="w-3 h-3" />
                        <span>{project.branch || 'main'}</span>
                      </div>
                    </div>
                    <Badge variant={project.status === 'active' ? 'default' : project.status === 'indexing' ? 'outline' : 'secondary'} className={project.status === 'indexing' ? 'animate-pulse border-blue-500 text-info' : ''}>
                      {project.status === 'indexing' && <Loader2 className="w-3 h-3 mr-1 animate-spin" />}
                      {project.status}
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="space-y-2 text-sm">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Files:</span>
                      <span className="font-semibold">{project.total_files.toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Symbols:</span>
                      <span className="font-semibold">{project.total_symbols.toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Relationships:</span>
                      <span className="font-semibold">{(project.total_relationships || 0).toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Language:</span>
                      <span className="font-semibold">{project.language || 'Multi'}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Indexed:</span>
                      <span className="font-semibold text-xs">
                        {project.last_indexed ? new Date(project.last_indexed).toLocaleDateString() : 'Never'}
                      </span>
                    </div>
                  </div>
                  <div className="mt-4 flex space-x-2">
                    <Button 
                      size="sm" 
                      variant="outline" 
                      className="flex-1"
                      onClick={() => {
                        setSelectedProject(project.name)
                        setActiveTab('search')
                      }}
                    >
                      <Search className="w-3 h-3 mr-1" />
                      Search
                    </Button>
                    <Button 
                      size="sm" 
                      variant="outline"
                      onClick={() => handleReindex(project.id)}
                      disabled={loading}
                      title="Re-index this project" aria-label="Re-index this project"
                    >
                      <RotateCw className="w-3 h-3" aria-hidden="true" />
                    </Button>
                    <Button 
                      size="sm" 
                      variant="outline"
                      onClick={() => setDeleting(project)}
                      disabled={loading}
                      title="Delete this project" aria-label="Delete this project"
                    >
                      <Trash2 className="w-3 h-3" aria-hidden="true" />
                    </Button>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </TabsContent>

        {/* Search Tab */}
        <TabsContent value="search" className="space-y-4">
          <Card className="glass-card">
            <CardHeader>
              <CardTitle>Code Search</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <Select value={selectedProject} onValueChange={setSelectedProject}>
                  <SelectTrigger aria-label="Select project">
                    <SelectValue placeholder="Select project" />
                  </SelectTrigger>
                  <SelectContent>
                    {projects.map(p => (
                      <SelectItem key={p.id} value={p.name}>
                        {p.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>

                <Select value={searchMode} onValueChange={(v) => setSearchMode(v as 'symbol' | 'semantic')}>
                  <SelectTrigger aria-label="Search mode">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="symbol">
                      <div className="flex items-center">
                        <FunctionSquare className="w-4 h-4 mr-2" />
                        Symbol Search
                      </div>
                    </SelectItem>
                    <SelectItem value="semantic">
                      <div className="flex items-center">
                        <FileSearch className="w-4 h-4 mr-2" />
                        Semantic Search
                      </div>
                    </SelectItem>
                  </SelectContent>
                </Select>

                <div className="flex space-x-2">
                  <Input
                    className="flex-1"
                    placeholder={searchMode === 'symbol' ? 'Search: function name...' : 'Search: user authentication...'}
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && handleSearch()}
                  />
                  <Button onClick={handleSearch} disabled={searching || !selectedProject}>
                    {searching ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Search className="w-4 h-4" />
                    )}
                  </Button>
                </div>
              </div>

              {searchResults.length > 0 && (
                <div className="text-xs text-muted-foreground">
                  Found {searchResults.length} results in {searchTime.toFixed(0)}ms
                </div>
              )}

              {/* PRD-62: Ask about code (US-016) */}
              <div className="border-t pt-4 mt-4">
                <div className="text-sm font-medium mb-2 text-muted-foreground">Ask about your code</div>
                <div className="flex space-x-2">
                  <Input
                    className="flex-1"
                    placeholder="e.g., What functions call authenticate? What depends on UserService?"
                    value={nlQuestion}
                    onChange={(e) => setNlQuestion(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && handleAskCode()}
                  />
                  <Button onClick={handleAskCode} disabled={nlLoading || !selectedProject || !nlQuestion.trim()} variant="secondary">
                    {nlLoading ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      'Ask'
                    )}
                  </Button>
                </div>

                {nlAnswer && (
                  <div className="mt-3 space-y-2">
                    <div className="flex items-center gap-2">
                      <Badge variant="outline">{nlAnswer.query_type}</Badge>
                    </div>
                    <div className="p-3 rounded-lg bg-muted/50 text-sm">
                      {nlAnswer.answer}
                    </div>
                    {nlAnswer.results && nlAnswer.results.length > 0 && (
                      <div className="space-y-1">
                        {nlAnswer.results.slice(0, 5).map((r: any, i: number) => (
                          <div key={i} className="text-xs text-muted-foreground font-mono p-1 bg-muted/30 rounded">
                            {r.symbol || r.name} {r.file && `— ${r.file}`}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          {/* Search Results */}
          <div className="space-y-3">
            {searchResults.map((result, idx) => (
              <Card key={idx} className="glass-card hover:border-primary/50 transition-all">
                <CardHeader>
                  <div className="flex items-start justify-between">
                    <div className="flex-1">
                      <div className="text-sm text-info font-mono">
                        {result.file_path}:{result.line_number}
                      </div>
                      <div className="text-xs text-muted-foreground mt-1">
                        {result.symbol_type}: {result.name}
                      </div>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Badge variant="outline">{result.symbol_type}</Badge>
                      {result.similarity && (
                        <Badge variant="secondary">
                          {(result.similarity * 100).toFixed(0)}%
                        </Badge>
                      )}
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="space-y-3">
                    <div className="text-sm font-mono bg-secondary/30 p-2 rounded">
                      {result.signature}
                    </div>
                    {result.docstring && (
                      <div className="text-sm text-muted-foreground">
                        {result.docstring}
                      </div>
                    )}
                    <pre className="text-xs bg-black/30 p-3 rounded overflow-x-auto">
                      <code>{result.code_snippet}</code>
                    </pre>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>

          {searchResults.length === 0 && searchQuery && !searching && (
            <div className="text-center py-12">
              <FileSearch className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
              <p className="text-sm text-muted-foreground">
                No results found for "{searchQuery}"
              </p>
            </div>
          )}
        </TabsContent>

        {/* Analytics Tab */}
        <TabsContent value="visualization" className="space-y-4">
          {selectedProject ? (
            <CodeGraphVisualization project={selectedProject} projectId={projects.find(p => p.name === selectedProject)?.id} />
          ) : (
            <Card className="glass-card">
              <CardContent className="py-12">
                <div className="text-center text-muted-foreground">
                  <Network className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p>Select a project from the search tab to visualize code relationships</p>
                </div>
              </CardContent>
            </Card>
          )}
        </TabsContent>
      </Tabs>

      {addProject}
    </div>
  )
}
