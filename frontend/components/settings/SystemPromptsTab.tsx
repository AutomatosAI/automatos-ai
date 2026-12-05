'use client'

import { useState, useEffect, useCallback } from 'react'
import { apiClient } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Textarea } from '@/components/ui/textarea'
import {
  FileText,
  Search,
  ChevronRight,
  History,
  Play,
  RotateCcw,
  Trash2,
  Check,
  Loader2,
  ArrowLeft,
  Save,
  X,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { EmptyState } from '@/components/shared'

// =====================================================================
// Types
// =====================================================================

interface PromptVersion {
  id: string
  version_number: number
  content: string
  change_note: string | null
  status: string
  created_by: string | null
  created_at: string
}

interface SystemPrompt {
  id: string
  slug: string
  display_name: string
  category: string
  description: string | null
  variables: Record<string, string> | null
  is_active: boolean
  active_version_number: number | null
  active_content: string | null
  version_count: number
  created_at: string
  updated_at: string
}

interface Category {
  category: string
  count: number
}

// =====================================================================
// Styling
// =====================================================================

const CATEGORY_COLORS: Record<string, string> = {
  personality: 'bg-violet-500/15 text-violet-400 border-violet-500/30',
  orchestrator: 'bg-info/15 text-info border-info/30',
  specialized: 'bg-warning/15 text-warning border-warning/30',
  persona: 'bg-success/15 text-success border-success/30',
}

const STATUS_COLORS: Record<string, string> = {
  active: 'bg-success/15 text-success border-success/30',
  draft: 'bg-warning/15 text-warning border-warning/30',
  archived: 'bg-zinc-500/15 text-zinc-400 border-zinc-500/30',
}

// =====================================================================
// Component
// =====================================================================

export function SystemPromptsTab() {
  const [prompts, setPrompts] = useState<SystemPrompt[]>([])
  const [categories, setCategories] = useState<Category[]>([])
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedPrompt, setSelectedPrompt] = useState<SystemPrompt | null>(null)
  const [versions, setVersions] = useState<PromptVersion[]>([])
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [editContent, setEditContent] = useState('')
  const [editNote, setEditNote] = useState('')
  const [showEditor, setShowEditor] = useState(false)
  const [activeTab, setActiveTab] = useState<'content' | 'versions'>('content')

  // ---------------------------------------------------------------
  // Data fetching
  // ---------------------------------------------------------------

  const fetchPrompts = useCallback(async () => {
    try {
      setLoading(true)
      const params = new URLSearchParams()
      if (selectedCategory) params.set('category', selectedCategory)
      if (searchQuery) params.set('search', searchQuery)
      const data = await apiClient.request(`/api/admin/prompts?${params}`)
      setPrompts(data)
    } catch (err) {
      console.error('Failed to fetch prompts:', err)
    } finally {
      setLoading(false)
    }
  }, [selectedCategory, searchQuery])

  const fetchCategories = useCallback(async () => {
    try {
      const data = await apiClient.request('/api/admin/prompts/categories')
      setCategories(data)
    } catch (err) {
      console.error('Failed to fetch categories:', err)
    }
  }, [])

  const fetchVersions = useCallback(async (promptId: string) => {
    try {
      const data = await apiClient.request(`/api/admin/prompts/${promptId}/versions`)
      setVersions(data)
    } catch (err) {
      console.error('Failed to fetch versions:', err)
    }
  }, [])

  useEffect(() => { fetchCategories() }, [fetchCategories])
  useEffect(() => { fetchPrompts() }, [fetchPrompts])

  // ---------------------------------------------------------------
  // Select prompt
  // ---------------------------------------------------------------

  const selectPrompt = (prompt: SystemPrompt) => {
    setSelectedPrompt(prompt)
    setEditContent(prompt.active_content || '')
    setEditNote('')
    setShowEditor(false)
    setActiveTab('content')
    fetchVersions(prompt.id)
  }

  // ---------------------------------------------------------------
  // Actions
  // ---------------------------------------------------------------

  const refreshSelected = async () => {
    if (!selectedPrompt) return
    await fetchPrompts()
    await fetchVersions(selectedPrompt.id)
    const updated = await apiClient.request(`/api/admin/prompts/${selectedPrompt.id}`)
    setSelectedPrompt(updated)
    setEditContent(updated.active_content || '')
  }

  const saveVersion = async (activate: boolean) => {
    if (!selectedPrompt || !editContent.trim()) return
    setSaving(true)
    try {
      await apiClient.request(`/api/admin/prompts/${selectedPrompt.id}/versions?activate=${activate}`, {
        method: 'POST',
        body: JSON.stringify({ content: editContent, change_note: editNote || null }),
      })
      setShowEditor(false)
      await refreshSelected()
    } catch (err) {
      console.error('Failed to save version:', err)
    } finally {
      setSaving(false)
    }
  }

  const activateVersion = async (versionId: string) => {
    if (!selectedPrompt) return
    try {
      await apiClient.request(`/api/admin/prompts/${selectedPrompt.id}/versions/${versionId}/activate`, { method: 'POST' })
      await refreshSelected()
    } catch (err) {
      console.error('Failed to activate version:', err)
    }
  }

  const rollback = async () => {
    if (!selectedPrompt) return
    try {
      await apiClient.request(`/api/admin/prompts/${selectedPrompt.id}/rollback`, { method: 'POST' })
      await refreshSelected()
    } catch (err) {
      console.error('Failed to rollback:', err)
    }
  }

  const deleteVersion = async (versionId: string) => {
    if (!selectedPrompt) return
    try {
      await apiClient.request(`/api/admin/prompts/${selectedPrompt.id}/versions/${versionId}`, { method: 'DELETE' })
      await fetchVersions(selectedPrompt.id)
    } catch (err) {
      console.error('Failed to delete version:', err)
    }
  }

  // ---------------------------------------------------------------
  // Render: List view
  // ---------------------------------------------------------------

  if (!selectedPrompt) {
    return (
      <div className="space-y-4">
        {/* Filters */}
        <div className="flex items-center gap-3 flex-wrap">
          <div className="relative flex-1 max-w-sm">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
            <Input
              placeholder="Search prompts..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-9"
            />
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            <button
              onClick={() => setSelectedCategory(null)}
              className={cn(
                'px-3 py-1.5 rounded-lg text-xs font-medium transition-colors',
                !selectedCategory ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:text-foreground'
              )}
            >
              All ({prompts.length})
            </button>
            {categories.map((cat) => (
              <button
                key={cat.category}
                onClick={() => setSelectedCategory(cat.category)}
                className={cn(
                  'px-3 py-1.5 rounded-lg text-xs font-medium transition-colors',
                  selectedCategory === cat.category ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:text-foreground'
                )}
              >
                {cat.category} ({cat.count})
              </button>
            ))}
          </div>
        </div>

        {/* List */}
        {loading ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
          </div>
        ) : prompts.length === 0 ? (
          <EmptyState icon={FileText} title="No prompts found" description="System prompts will appear here once created." />
        ) : (
          <div className="grid gap-3">
            {prompts.map((prompt) => (
              <button
                key={prompt.id}
                onClick={() => selectPrompt(prompt)}
                className="flex items-center justify-between w-full p-4 rounded-xl border border-border/50 hover:border-primary/30 hover:bg-secondary/20 transition-all text-left group"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="font-medium text-sm">{prompt.display_name}</span>
                    <Badge variant="outline" className={cn('text-[10px]', CATEGORY_COLORS[prompt.category] || '')}>
                      {prompt.category}
                    </Badge>
                    {prompt.active_version_number && (
                      <span className="text-xs text-muted-foreground">v{prompt.active_version_number}</span>
                    )}
                  </div>
                  <p className="text-xs text-muted-foreground truncate">{prompt.description || prompt.slug}</p>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-muted-foreground">
                    {prompt.version_count} version{prompt.version_count !== 1 ? 's' : ''}
                  </span>
                  <ChevronRight className="w-4 h-4 text-muted-foreground group-hover:text-primary transition-colors" />
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    )
  }

  // ---------------------------------------------------------------
  // Render: Detail view
  // ---------------------------------------------------------------

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center gap-3">
        <Button variant="ghost" size="icon" onClick={() => setSelectedPrompt(null)}>
          <ArrowLeft className="w-4 h-4" />
        </Button>
        <FileText className="w-5 h-5 text-warning" />
        <h2 className="text-base font-semibold">{selectedPrompt.display_name}</h2>
        <Badge variant="outline" className={CATEGORY_COLORS[selectedPrompt.category] || ''}>
          {selectedPrompt.category}
        </Badge>
      </div>

      {/* Sub-tabs */}
      <div className="flex items-center gap-1">
        {(['content', 'versions'] as const).map((tab) => (
          <button
            key={tab}
            onClick={() => setActiveTab(tab)}
            className={cn(
              'px-4 py-2 rounded-lg text-sm font-medium transition-colors',
              activeTab === tab ? 'bg-primary/15 text-primary' : 'text-muted-foreground hover:text-foreground'
            )}
          >
            {tab === 'content' && <FileText className="w-3.5 h-3.5 inline mr-1.5" />}
            {tab === 'versions' && <History className="w-3.5 h-3.5 inline mr-1.5" />}
            {tab.charAt(0).toUpperCase() + tab.slice(1)}
          </button>
        ))}
      </div>

      {/* CONTENT */}
      {activeTab === 'content' && (
        <div className="space-y-4">
          <div className="flex items-center gap-3 flex-wrap">
            <code className="text-xs bg-secondary/50 px-2 py-1 rounded">{selectedPrompt.slug}</code>
            {selectedPrompt.variables && (
              <div className="flex gap-1.5 flex-wrap">
                {Object.keys(selectedPrompt.variables).map((v) => (
                  <Badge key={v} variant="outline" className="text-[10px]">
                    {'{' + v + '}'}
                  </Badge>
                ))}
              </div>
            )}
          </div>

          {showEditor ? (
            <div className="space-y-3">
              <Textarea
                value={editContent}
                onChange={(e) => setEditContent(e.target.value)}
                rows={16}
                className="font-mono text-sm"
                placeholder="Enter prompt content..."
              />
              <Input
                value={editNote}
                onChange={(e) => setEditNote(e.target.value)}
                placeholder="Change note (optional)"
                className="max-w-md"
              />
              <div className="flex items-center gap-2">
                <Button onClick={() => saveVersion(false)} disabled={saving || !editContent.trim()} variant="outline" size="sm">
                  {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin mr-1.5" /> : <Save className="w-3.5 h-3.5 mr-1.5" />}
                  Save as Draft
                </Button>
                <Button onClick={() => saveVersion(true)} disabled={saving || !editContent.trim()} size="sm">
                  {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin mr-1.5" /> : <Play className="w-3.5 h-3.5 mr-1.5" />}
                  Save & Activate
                </Button>
                <Button variant="ghost" size="sm" onClick={() => { setShowEditor(false); setEditContent(selectedPrompt.active_content || '') }}>
                  <X className="w-3.5 h-3.5 mr-1.5" />Cancel
                </Button>
              </div>
            </div>
          ) : (
            <div className="space-y-3">
              <pre className="p-4 rounded-xl bg-secondary/30 border border-border/50 text-sm whitespace-pre-wrap font-mono leading-relaxed max-h-[500px] overflow-y-auto">
                {selectedPrompt.active_content || '(no active content)'}
              </pre>
              <div className="flex items-center gap-2">
                <Button size="sm" onClick={() => setShowEditor(true)}>
                  <FileText className="w-3.5 h-3.5 mr-1.5" />Edit Prompt
                </Button>
                <Button size="sm" variant="outline" onClick={rollback}>
                  <RotateCcw className="w-3.5 h-3.5 mr-1.5" />Rollback
                </Button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* VERSIONS */}
      {activeTab === 'versions' && (
        <div className="space-y-2">
          {versions.length === 0 ? (
            <p className="text-sm text-muted-foreground py-8 text-center">No versions</p>
          ) : (
            versions.map((v) => (
              <div key={v.id} className="flex items-center justify-between p-3 rounded-xl border border-border/50 hover:border-border transition-colors">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium">v{v.version_number}</span>
                    <Badge variant="outline" className={cn('text-[10px]', STATUS_COLORS[v.status] || '')}>{v.status}</Badge>
                    {v.change_note && <span className="text-xs text-muted-foreground truncate">{v.change_note}</span>}
                  </div>
                  <p className="text-xs text-muted-foreground mt-0.5">
                    {new Date(v.created_at).toLocaleString()}{v.created_by && ` by ${v.created_by}`}
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  {v.status !== 'active' && (
                    <Button variant="ghost" size="icon" className="h-7 w-7" onClick={() => activateVersion(v.id)} title="Activate">
                      <Check className="w-3.5 h-3.5" />
                    </Button>
                  )}
                  {v.status === 'draft' && (
                    <Button variant="ghost" size="icon" className="h-7 w-7 text-destructive" onClick={() => deleteVersion(v.id)} title="Delete draft">
                      <Trash2 className="w-3.5 h-3.5" />
                    </Button>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}
