'use client'

import { useEffect, useRef, useState } from 'react'
import { Github, Loader2 } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { apiClient } from '@/lib/api-client'

const NEW_PROJECT = {
  project_name: '',
  github_url: '',
  branch: 'main',
  auth_token: '',
  exclude_patterns: 'node_modules,__pycache__,.git,dist,build,.next',
}
type NewProject = typeof NEW_PROJECT

const NEEDS_NAME_AND_URL = 'Project name and GitHub URL are required'

interface AddProjectDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  /** The server has taken the repository: read the projects again. */
  readonly onIndexed: () => Promise<void>
}

function indexRepository(project: NewProject) {
  return apiClient.codegraphIndexGithub({
    project_name: project.project_name,
    github_url: project.github_url,
    branch: project.branch || 'main',
    auth_token: project.auth_token || undefined,
    exclude_patterns: project.exclude_patterns.split(',').map((pattern) => pattern.trim()).filter((pattern) => pattern.length > 0),
  })
}

/** The form's state and its one action. What went wrong is said in the dialog, or in a toast once it is closed. */
function useNewProject({ open, onOpenChange, onIndexed }: AddProjectDialogProps) {
  const [project, setProject] = useState<NewProject>(NEW_PROJECT)
  const [indexing, setIndexing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const isOpen = useRef(open)
  useEffect(() => {
    isOpen.current = open
  }, [open])

  const submit = async () => {
    if (!project.project_name || !project.github_url) {
      setError(NEEDS_NAME_AND_URL)
      return
    }
    setIndexing(true)
    setError(null)
    try {
      await indexRepository(project)
    } catch (failure) {
      const reason = failure instanceof Error && failure.message ? failure.message : 'Failed to index repository'
      setError(reason)
      if (!isOpen.current) toast.error('Could not index the repository', { description: reason })
      return
    } finally {
      setIndexing(false)
    }
    setProject(NEW_PROJECT)
    onOpenChange(false)
    await onIndexed()
  }

  const change = (field: keyof NewProject) => (event: { target: { value: string } }) => {
    const { value } = event.target
    setProject((current) => ({ ...current, [field]: value }))
  }
  return { project, change, indexing, error, submit }
}

/** Index a GitHub repository: its name, address, branch, an optional token and what to leave out. */
export function AddProjectDialog({ open, onOpenChange, onIndexed }: AddProjectDialogProps) {
  const { project, change, indexing, error, submit } = useNewProject({ open, onOpenChange, onIndexed })
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="glass-card max-w-2xl">
        <DialogHeader>
          <DialogTitle>Index GitHub Repository</DialogTitle>
        </DialogHeader>
        <div className="space-y-4 py-4">
          <div>
            <Label htmlFor="codegraph-name">Project Name</Label>
            <Input id="codegraph-name" placeholder="my-awesome-project" value={project.project_name} onChange={change('project_name')} />
          </div>
          <div>
            <Label htmlFor="codegraph-url">GitHub Repository URL</Label>
            <Input id="codegraph-url" placeholder="https://github.com/username/repo.git" value={project.github_url} onChange={change('github_url')} />
          </div>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <Label htmlFor="codegraph-branch">Branch</Label>
              <Input id="codegraph-branch" placeholder="main" value={project.branch} onChange={change('branch')} />
            </div>
            <div>
              <Label htmlFor="codegraph-token">Auth Token (Optional)</Label>
              <Input id="codegraph-token" type="password" placeholder="ghp_..." value={project.auth_token} onChange={change('auth_token')} />
            </div>
          </div>
          <div>
            <Label htmlFor="codegraph-exclude">Exclude Patterns (comma-separated)</Label>
            <Textarea id="codegraph-exclude" placeholder="node_modules,__pycache__,.git" value={project.exclude_patterns}
              onChange={change('exclude_patterns')} rows={2} />
            <p className="text-xs text-muted-foreground mt-1">Patterns to exclude from indexing (e.g., node_modules, dist, build)</p>
          </div>
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
          <Button onClick={() => void submit()} disabled={indexing}>
            {indexing ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Github className="w-4 h-4 mr-2" />}
            {indexing ? 'Indexing...' : 'Index Repository'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
