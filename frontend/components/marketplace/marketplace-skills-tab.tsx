'use client'

import { useState, useEffect, useCallback, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Zap,
  CheckCircle,
  Loader2,
  Download,
  Trash2,
} from 'lucide-react'
import { Card, CardContent, CardHeader } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'
import { Button } from '@/components/ui/button'
import { ErrorState, StatusBadge, PremiumIcon } from '@/components/shared'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useViewMode } from '@/hooks/use-view-mode'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { apiClient } from '@/lib/api-client'
import { toast } from 'sonner'
import { useSystemRole } from '@/contexts/role-context'
import { GitHubImportModal } from './github-import-modal'
import { RemoveFromWorkspace } from './remove-from-workspace'
import {
  ADDED_LABEL, ADDING_LABEL, ADD_LABEL, IN_WORKSPACE, addNamed, addedToast, alreadyAddedToast, removeNamed, removedToast,
} from './words'
import { BASELINE_SKILLS_REPO_LABEL, BASELINE_SKILLS_REPO_URL } from '@/lib/baseline-skills'

// ===================================================================
// Types
// ===================================================================

export interface Skill {
  id: number
  name: string
  description: string | null
  category: string | null
  skill_version: string | null
  tags: string[] | null
  estimated_tokens: number
  skill_source: string | null
  is_enabled: boolean
}

interface EnabledSkill {
  skill_id: number
  name: string
  description: string | null
  category: string | null
  skill_version: string | null
  tags: string[] | null
  estimated_tokens: number
  skill_source: string | null
  enabled_at: string | null
  /** 'workspace': the workspace's own skill, made here or copied from a Marketplace one. */
  origin?: 'marketplace' | 'workspace'
}

interface MarketplaceSkillsTabProps {
  searchQuery: string
  workspaceId: string
}

/**
 * Whether a skill came from the Marketplace, so it can be taken out here and added again. The workspace's own skill
 * is deleted in its editor, under Agents.
 */
function canRemove(skill: EnabledSkill): boolean {
  return skill.origin !== 'workspace'
}

/** Whether a skill answers the page's search. An empty search keeps every skill. */
function matchesSearch(skill: Skill | EnabledSkill, query: string): boolean {
  const words = [skill.name, skill.description, skill.category, ...(skill.tags || [])]
  return !query || words.some((word) => word?.toLowerCase().includes(query))
}

// ===================================================================
// Component
// ===================================================================

export function MarketplaceSkillsTab({ searchQuery, workspaceId }: MarketplaceSkillsTabProps) {
  const [viewMode, setViewMode] = useViewMode('mp-skills')
  const [available, setAvailable] = useState<Skill[]>([])
  const [enabled, setEnabled] = useState<EnabledSkill[]>([])
  // The first read of the skills to add, and a try again. A read after a change keeps the cards on screen.
  const [loading, setLoading] = useState(true)
  const [availableError, setAvailableError] = useState<unknown>(null)
  const [enabledError, setEnabledError] = useState<unknown>(null)
  const [enabling, setEnabling] = useState<number | null>(null)
  const [removing, setRemoving] = useState<EnabledSkill | null>(null)
  // A fresh install has no skills. Admins (the local operator is super_admin)
  // get a one-click import of the free baseline library from the empty state.
  const [showImport, setShowImport] = useState(false)
  const { isAdmin } = useSystemRole()

  const { data: iconMappings = {} } = useSystemIcons()

  const fetchEnabled = useCallback(async () => {
    if (!workspaceId) return
    try {
      const data: any = await apiClient.get(`/api/workspaces/${workspaceId}/skills`)
      setEnabled(data.items || [])
      setEnabledError(null)
    } catch (error) {
      console.error('The skills of the workspace did not load:', error)
      setEnabledError(error)
    }
  }, [workspaceId])

  const fetchAvailable = useCallback(async () => {
    if (!workspaceId) return
    try {
      const data: any = await apiClient.get(
        `/api/workspaces/${workspaceId}/skills/available`
      )
      setAvailable(data.items || [])
      setAvailableError(null)
    } catch (error) {
      console.error('The Marketplace skills did not load:', error)
      setAvailableError(error)
    } finally {
      setLoading(false)
    }
  }, [workspaceId])

  const loadAll = useCallback(() => {
    setLoading(true)
    void fetchEnabled()
    void fetchAvailable()
  }, [fetchEnabled, fetchAvailable])

  useEffect(() => {
    loadAll()
  }, [loadAll])

  const enableSkill = async (skillId: number, skillName: string) => {
    setEnabling(skillId)
    try {
      await apiClient.post(`/api/workspaces/${workspaceId}/skills`, {
        skill_id: skillId,
      })
      const added = addedToast('Skill', skillName)
      toast.success(added.title, { description: added.description })
      await fetchEnabled()
      await fetchAvailable()
    } catch (error: any) {
      const msg = error?.message || 'Try again in a moment.'
      // The server's own words for a skill that is here already.
      if (msg.includes('already enabled') || msg.includes('409')) {
        const already = alreadyAddedToast(skillName)
        toast.info(already.title, { description: already.description })
      } else {
        toast.error('The skill was not added', { description: msg })
      }
    } finally {
      setEnabling(null)
    }
  }

  // Once the question is answered. A refusal keeps the question open.
  const disableSkill = async (skillId: number, skillName: string) => {
    try {
      await apiClient.delete(`/api/workspaces/${workspaceId}/skills/${skillId}`)
    } catch (error: any) {
      toast.error('The skill was not removed', { description: error?.message || 'Try again in a moment.' })
      throw error
    }
    const removed = removedToast('Skill', skillName)
    toast.success(removed.title, { description: removed.description })
    await fetchEnabled()
    await fetchAvailable()
  }

  // The page's search covers both lists: the skills to add and the added ones (PRD-315 4.6).
  const query = searchQuery.toLowerCase().trim()
  const filteredAvailable = useMemo(
    () => available.filter((skill) => !skill.is_enabled && matchesSearch(skill, query)),
    [available, query],
  )
  const shownEnabled = useMemo(() => enabled.filter((skill) => matchesSearch(skill, query)), [enabled, query])
  const onlyEnabledMatch = Boolean(query) && filteredAvailable.length === 0 && shownEnabled.length > 0

  // Loading skeleton (matches plugin tab)
  if (loading) {
    return (
      <div className="space-y-6">
        {viewMode === 'list' ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {[...Array(6)].map((_, i) => (
              <div key={i} className="h-16 glass-card animate-pulse rounded-xl" />
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
            {[...Array(8)].map((_, i) => (
              <Card key={i} className="glass-card animate-pulse">
                <CardHeader className="pb-2">
                  <div className="flex items-center gap-3">
                    <div className="w-10 h-10 bg-secondary/50 rounded-lg" />
                    <div className="space-y-2">
                      <div className="h-4 w-24 bg-secondary/50 rounded" />
                      <div className="h-3 w-32 bg-secondary/50 rounded" />
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="h-8 w-full bg-secondary/50 rounded mt-2" />
                  <div className="h-6 w-20 bg-secondary/50 rounded mt-3" />
                </CardContent>
              </Card>
            ))}
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header Stats */}
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-xl font-semibold">Skills Library</h3>
          <p className="text-sm text-muted-foreground">
            Inject specialised methodology into your agents with curated skills
          </p>
        </div>
        <div className="flex items-center gap-3">
          {!enabledError && (
            <StatusBadge size="sm" status="success" dot>
              {enabled.length} {ADDED_LABEL}
            </StatusBadge>
          )}
          {!availableError && (
            <StatusBadge size="sm" status="info">
              {available.length} Available
            </StatusBadge>
          )}
        </div>
      </div>

      {/* The page's search box covers this tab (PRD-315 2.35) */}
      <div className="flex items-center justify-end">
        <ViewToggle value={viewMode} onChange={setViewMode} />
      </div>

      {/* Available Skills */}
      {availableError ? (
        <ErrorState title="The skills did not load" error={availableError} onRetry={loadAll} />
      ) : onlyEnabledMatch ? null : filteredAvailable.length === 0 ? (
        <div className="text-center py-12">
          <div className="w-16 h-16 rounded-lg bg-secondary/30 flex items-center justify-center mx-auto mb-4">
            {iconMappings['global_skill'] ? (
              <PremiumIcon name={iconMappings['global_skill']} size={32} />
            ) : (
              <Zap className="w-8 h-8 text-muted-foreground" />
            )}
          </div>
          <h3 className="text-lg font-semibold mb-2">No skills found</h3>
          <p className="text-muted-foreground mb-4">
            {searchQuery
              ? `No skills match "${searchQuery}"`
              : `No Marketplace skills yet. Start with the free baseline skills at ${BASELINE_SKILLS_REPO_LABEL}: Capabilities › Plugins › Import from GitHub.`}
          </p>
          {isAdmin && !searchQuery && (
            <Button size="sm" onClick={() => setShowImport(true)}>
              Import the baseline skills
            </Button>
          )}
        </div>
      ) : viewMode === 'list' ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {filteredAvailable.map(skill => (
            <SkillListCard
              key={skill.id}
              skill={skill}
              isEnabled={false}
              isEnabling={enabling === skill.id}
              onEnable={() => enableSkill(skill.id, skill.name)}
              iconName={(skill.category && iconMappings[skill.category]) || iconMappings['global_skill'] || null}
            />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
          <AnimatePresence>
            {filteredAvailable.map((skill, index) => (
              <SkillGridCard
                key={skill.id}
                skill={skill}
                index={index}
                isEnabled={false}
                isEnabling={enabling === skill.id}
                onEnable={() => enableSkill(skill.id, skill.name)}
                onDetails={() => toast.info(skill.name, { description: skill.description || 'No description' })}
                iconName={(skill.category && iconMappings[skill.category]) || iconMappings['global_skill'] || null}
              />
            ))}
          </AnimatePresence>
        </div>
      )}

      {/* The skills of this workspace */}
      {/* When both reads failed the one error above stands for both: its try again reads both. */}
      {enabledError ? !availableError && (
        <ErrorState title="The skills in your workspace did not load" error={enabledError} onRetry={fetchEnabled} />
      ) : shownEnabled.length > 0 && (
        <div className="space-y-3">
          <div className="flex items-center gap-2">
            <CheckCircle className="w-4 h-4 text-primary" />
            <h4 className="text-sm font-semibold text-primary uppercase tracking-wider">
              {IN_WORKSPACE}
            </h4>
            <StatusBadge size="sm" status="success">{shownEnabled.length}</StatusBadge>
          </div>
          {viewMode === 'list' ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {shownEnabled.map(skill => (
                <SkillListCard
                  key={skill.skill_id}
                  skill={skill}
                  isEnabled
                  onDisable={canRemove(skill) ? () => setRemoving(skill) : undefined}
                  iconName={(skill.category && iconMappings[skill.category]) || iconMappings['global_skill'] || null}
                />
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
              <AnimatePresence>
                {shownEnabled.map((skill, index) => (
                  <SkillGridCard
                    key={skill.skill_id}
                    skill={skill}
                    index={index}
                    isEnabled
                    onDisable={() => setRemoving(skill)}
                    onDetails={() => toast.info(skill.name, { description: skill.description || 'No description' })}
                    iconName={(skill.category && iconMappings[skill.category]) || iconMappings['global_skill'] || null}
                  />
                ))}
              </AnimatePresence>
            </div>
          )}
        </div>
      )}

      <RemoveFromWorkspace
        kind="skill"
        name={removing?.name ?? null}
        onClose={() => setRemoving(null)}
        onRemove={async () => { if (removing) await disableSkill(removing.skill_id, removing.name) }}
      />

      {isAdmin && (
        <GitHubImportModal
          open={showImport}
          onClose={() => setShowImport(false)}
          onImportComplete={fetchAvailable}
          initialUrl={BASELINE_SKILLS_REPO_URL}
        />
      )}
    </div>
  )
}

// ===================================================================
// Skill List Card (compact view — matches plugin list card)
// ===================================================================

interface SkillListCardProps {
  skill: Skill | EnabledSkill
  isEnabled: boolean
  isEnabling?: boolean
  onEnable?: () => void
  onDisable?: () => void
  iconName?: string | null
}

export function SkillListCard({ skill, isEnabled, isEnabling, onEnable, onDisable, iconName }: SkillListCardProps) {
  const name = skill.name
  const tokens = skill.estimated_tokens

  return (
    <Card className="glass-card hover:border-primary/20 transition-all">
      <CardContent className="p-3">
        <div className="flex items-center gap-3">
          {iconName ? (
            <PremiumIcon name={iconName} size={36} className="text-primary shrink-0" />
          ) : (
            <Zap className="w-8 h-8 text-primary shrink-0" />
          )}
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-sm truncate">{name}</span>
              {skill.category && (
                <StatusBadge size="sm" status="neutral" className="shrink-0">
                  {skill.category}
                </StatusBadge>
              )}
            </div>
            <div className="flex items-center gap-2 text-xs text-muted-foreground mt-0.5">
              {tokens > 0 && <span>~{tokens} tokens</span>}
              {skill.skill_source && (
                <>
                  {tokens > 0 && <span>&middot;</span>}
                  <span>{skill.skill_source}</span>
                </>
              )}
            </div>
          </div>
          {isEnabled ? onDisable && (
            <Button
              size="sm"
              variant="ghost"
              className="h-8 w-8 p-0 shrink-0 text-destructive hover:text-destructive"
              aria-label={removeNamed(name)}
              onClick={onDisable}
            >
              <Trash2 className="h-4 w-4" aria-hidden="true" />
            </Button>
          ) : (
            <Button
              variant="ghost"
              size="sm"
              className="h-8 w-8 p-0 shrink-0"
              aria-label={addNamed(name)}
              onClick={onEnable}
              disabled={isEnabling}
            >
              {isEnabling ? <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" /> : <Download className="w-4 h-4" aria-hidden="true" />}
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

// ===================================================================
// Skill Grid Card (expanded view — matches plugin grid card)
// ===================================================================

interface SkillGridCardProps {
  skill: Skill | EnabledSkill
  index: number
  isEnabled: boolean
  isEnabling?: boolean
  onEnable?: () => void
  onDisable?: () => void
  onDetails?: () => void
  iconName?: string | null
}

export function SkillGridCard({ skill, index, isEnabled, isEnabling, onEnable, onDisable, onDetails, iconName }: SkillGridCardProps) {
  const name = skill.name
  const tokens = skill.estimated_tokens
  const version = skill.skill_version

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 20 }}
      transition={{ delay: Math.min(index * 0.05, 0.5) }}
    >
      <Card className="glass-card card-glow hover:border-primary/20 transition-all duration-300">
        <CardHeader className="pb-3">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3 flex-1 min-w-0">
              {iconName ? (
                <PremiumIcon name={iconName} size={40} className="text-primary shrink-0" />
              ) : (
                <Zap className="w-10 h-10 text-primary shrink-0" />
              )}
              <div className="flex-1 min-w-0">
                <h3 className="font-semibold text-foreground line-clamp-1">{name}</h3>
                <p className="text-xs text-muted-foreground">
                  {version && <>v{version}</>}
                  {skill.skill_source && (
                    <>{version && <> &middot; </>}{skill.skill_source}</>
                  )}
                </p>
              </div>
            </div>
            {isEnabled && (
              <StatusBadge size="sm" status="success" className="flex-shrink-0">
                <CheckCircle className="w-2.5 h-2.5 mr-0.5" />
                {ADDED_LABEL}
              </StatusBadge>
            )}
          </div>
        </CardHeader>

        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground line-clamp-2">
            {skill.description || 'No description available'}
          </p>

          {/* Category + Tags */}
          <div className="flex flex-wrap gap-1.5">
            {skill.category && (
              <StatusBadge size="sm" status="neutral">
                {skill.category}
              </StatusBadge>
            )}
            {(skill.tags || []).slice(0, 3).map(tag => (
              <StatusBadge key={tag} size="sm" status="neutral">
                {tag}
              </StatusBadge>
            ))}
          </div>

          {/* Token estimate */}
          {tokens > 0 && (
            <div className="text-xs text-muted-foreground pb-2">
              ~{tokens} tokens
            </div>
          )}
        </CardContent>
        <Separator />
        <div className="flex items-center justify-between px-6 py-3">
          <Button variant="ghost" size="sm"
            onClick={onDetails}
            className="text-muted-foreground hover:text-foreground p-0 h-auto">
            Details
          </Button>
          {isEnabled ? (
            <Button size="sm" variant="secondary"
              className="bg-secondary/50 hover:bg-secondary border border-white/10">
              <CheckCircle className="w-3 h-3 mr-2" />
              {ADDED_LABEL}
            </Button>
          ) : (
            <Button size="sm" variant="outline"
              onClick={onEnable}
              disabled={isEnabling}>
              {isEnabling ? ADDING_LABEL : ADD_LABEL}
            </Button>
          )}
        </div>
      </Card>
    </motion.div>
  )
}
