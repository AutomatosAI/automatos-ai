'use client'

import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Sparkles,
  CheckCircle,
  Loader2,
  Star,
  Download,
  Terminal,
  Zap,
  Cpu,
  ArrowUpDown,
  Github,
  Upload,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { ErrorState, StatusBadge } from '@/components/shared'
import { Card, CardContent, CardHeader } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { toast } from 'sonner'
import { PremiumIcon } from '@/components/shared'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useViewMode } from '@/hooks/use-view-mode'
import { apiClient } from '@/lib/api-client'
import { useSystemRole } from '@/contexts/role-context'
import { MarketplacePluginDetailModal } from './marketplace-plugin-detail-modal'
import { GitHubImportModal } from './github-import-modal'
import { CloudItemBadges } from './cloud/cloud-item-badges'
import { ListEnd } from '@/components/shared/list-end'
import type { PluginCategory, PluginSummary } from './plugin-types'
import { useMarketplaceAccess } from './access/marketplace-access'
import { ALL_PLUGINS, FEATURED_TITLE, PLUGINS_LINE } from './public/copy'
import { RemoveFromWorkspace } from './remove-from-workspace'
import { POPULAR_ORDER, useMarketplacePlugins } from './use-marketplace-plugins'
import {
  ADDED_BY_WORKSPACES, ADDED_LABEL, ADDING_LABEL, ADD_LABEL, addNamed, addedTimes, addedToast, alreadyAddedToast, removedToast,
} from './words'

// ===================================================================
// Types
// ===================================================================

const ALL_CATEGORIES = 'all'

interface MarketplacePluginsTabProps {
  searchQuery: string
  workspaceId?: string
}

// ===================================================================
// Component
// ===================================================================

export function MarketplacePluginsTab({ searchQuery, workspaceId }: MarketplacePluginsTabProps) {
  const [viewMode, setViewMode] = useViewMode('mp-plugins')
  const { data: iconMappings = {} } = useSystemIcons()
  const globalPluginIcon = iconMappings['global_plugin'] || null

  // Admin controls follow the backend's system_role (super_admin ⊇ admin), the
  // same gate the admin routes enforce. The local operator is super_admin, so a
  // fresh local install sees Import from GitHub; a Clerk email domain never did.
  const { isAdmin } = useSystemRole()

  // State
  const [categories, setCategories] = useState<PluginCategory[]>([])
  const [enabledPluginIds, setEnabledPluginIds] = useState<Set<string>>(new Set())
  const [selectedCategory, setSelectedCategory] = useState(ALL_CATEGORIES)
  const [sortBy, setSortBy] = useState<string>(POPULAR_ORDER)
  const [enablingId, setEnablingId] = useState<string | null>(null)
  const [selectedPluginId, setSelectedPluginId] = useState<string | null>(null)
  const [removing, setRemoving] = useState<PluginSummary | null>(null)
  const [showImportModal, setShowImportModal] = useState(false)

  // Workspace ID: prop (e.g. admin override) wins, else localStorage fallback.
  const getWorkspaceId = useCallback((): string | null => {
    if (workspaceId) return workspaceId
    if (typeof window === 'undefined') return null
    return localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org')
  }, [workspaceId])

  // Fetch categories
  useEffect(() => {
    async function fetchCategories() {
      try {
        const data = await apiClient.get('/api/marketplace/plugins/categories')
        setCategories(data as PluginCategory[])
      } catch (err) {
        console.error('Failed to fetch plugin categories:', err)
      }
    }
    fetchCategories()
  }, [])

  // Fetch enabled plugins for workspace
  useEffect(() => {
    async function fetchEnabledPlugins() {
      const wsId = getWorkspaceId()
      if (!wsId) return

      try {
        const data: any = await apiClient.get(`/api/workspaces/${wsId}/plugins`)
        const ids = new Set<string>(
          (data?.items || []).map((item: any) => item.plugin_id)
        )
        setEnabledPluginIds(ids)
      } catch (err) {
        console.error('Failed to fetch enabled plugins:', err)
      }
    }
    fetchEnabledPlugins()
  }, [getWorkspaceId])

  // The approved plugins of this category (+ pending for admins), a page at a time
  const catalogue = useMarketplacePlugins({
    category: selectedCategory === ALL_CATEGORIES ? null : selectedCategory,
    sort: sortBy,
    search: searchQuery,
    isAdmin,
  })
  const { shown: filteredPlugins, refresh: fetchAllPlugins } = catalogue

  // Add the plugin to the workspace
  const handleEnable = async (pluginId: string, pluginName: string) => {
    const wsId = getWorkspaceId()
    if (!wsId) {
      toast.error('No workspace', { description: 'No active workspace found. Please select a workspace.' })
      return
    }

    setEnablingId(pluginId)
    try {
      await apiClient.post(`/api/workspaces/${wsId}/plugins`, {
        plugin_id: pluginId,
      })

      // Update local state
      setEnabledPluginIds((prev) => new Set([...prev, pluginId]))

      // Update enable_count in local data
      catalogue.moveEnableCount(pluginId, 1)

      const added = addedToast('Plugin', pluginName)
      toast(added.title, { description: added.description })
    } catch (err: any) {
      const msg = err?.message || 'Try again in a moment.'
      // The server's own words for a plugin that is here already.
      if (msg.includes('already enabled') || msg.includes('409')) {
        const already = alreadyAddedToast(pluginName)
        toast(already.title, { description: already.description })
        setEnabledPluginIds((prev) => new Set([...prev, pluginId]))
      } else {
        toast.error('The plugin was not added', { description: msg })
      }
    } finally {
      setEnablingId(null)
    }
  }

  // Remove the plugin from the workspace, once the question is answered. A refusal keeps the question open.
  const handleRemove = async (pluginId: string, pluginName: string) => {
    const wsId = getWorkspaceId()
    if (!wsId) return

    try {
      await apiClient.delete(`/api/workspaces/${wsId}/plugins/${pluginId}`)

      // Update local state
      setEnabledPluginIds((prev) => {
        const next = new Set(prev)
        next.delete(pluginId)
        return next
      })

      // Decrement enable_count in local data
      catalogue.moveEnableCount(pluginId, -1)

      const removed = removedToast('Plugin', pluginName)
      toast(removed.title, { description: removed.description })
      setSelectedPluginId(null)
    } catch (err: any) {
      toast.error('The plugin was not removed', { description: err?.message || 'Try again in a moment.' })
      throw err
    }
  }

  // The plugin whose details are open: what Remove names
  const selectedPlugin = catalogue.all.find((p) => p.id === selectedPluginId) ?? null

  // Loading skeleton
  if (catalogue.isLoading) {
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
      {/* PRD-315 4.7: the page's title is the only one, so this row is what the tab is for, the counts and the import. */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          {PLUGINS_LINE}
        </p>
        <div className="flex flex-wrap items-center gap-3">
          {isAdmin && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => setShowImportModal(true)}
              className="gap-2"
            >
              <Github className="w-4 h-4" />
              <Upload className="w-3.5 h-3.5" />
              Import from GitHub
            </Button>
          )}
          <StatusBadge size="sm" status="success" dot>
            {enabledPluginIds.size} {ADDED_LABEL}
          </StatusBadge>
          <StatusBadge size="sm" status="info">
            {catalogue.available.toLocaleString()} Available
          </StatusBadge>
        </div>
      </div>

      {/* Category Filter Pills + Sort */}
      <div className="flex items-center justify-between gap-4">
        <div className="flex gap-2 overflow-x-auto pb-1 scrollbar-thin scrollbar-thumb-secondary scrollbar-track-transparent flex-1">
          <Button
            variant={selectedCategory === ALL_CATEGORIES ? 'default' : 'outline'}
            size="sm"
            onClick={() => setSelectedCategory(ALL_CATEGORIES)}
            className={`whitespace-nowrap flex-shrink-0 ${
              selectedCategory === ALL_CATEGORIES
                ? 'bg-secondary border-primary/50 text-foreground font-semibold'
                : 'border-secondary text-muted-foreground hover:bg-secondary'
            }`}
          >
            {ALL_PLUGINS}
          </Button>
          {categories.map((cat) => (
            <Button
              key={cat.id}
              variant={selectedCategory === cat.slug ? 'default' : 'outline'}
              size="sm"
              onClick={() => setSelectedCategory(cat.slug)}
              className={`whitespace-nowrap flex-shrink-0 ${
                selectedCategory === cat.slug
                  ? 'bg-secondary border-primary/50 text-foreground font-semibold'
                  : 'border-secondary text-muted-foreground hover:bg-secondary'
              }`}
            >
              {cat.icon && <span className="mr-1">{cat.icon}</span>}
              {cat.name}
            </Button>
          ))}
        </div>

        <div className="flex items-center gap-2 flex-shrink-0">
          <Select value={sortBy} onValueChange={setSortBy}>
            <SelectTrigger aria-label="Sort plugins" className="w-[140px] bg-secondary/50 border-secondary">
              <ArrowUpDown className="w-3 h-3 mr-1" aria-hidden="true" />
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={POPULAR_ORDER}>Popular</SelectItem>
              <SelectItem value="newest">Newest</SelectItem>
              <SelectItem value="name">Name</SelectItem>
            </SelectContent>
          </Select>
          <ViewToggle value={viewMode} onChange={setViewMode} />
        </div>
      </div>

      {/* Plugins Grid */}
      {catalogue.error ? (
        <ErrorState title="The plugins did not load" error={catalogue.error} onRetry={fetchAllPlugins} />
      ) : filteredPlugins.length === 0 ? (
        <div className="text-center py-12">
          <div className="w-16 h-16 rounded-lg bg-secondary/30 flex items-center justify-center mx-auto mb-4">
            {globalPluginIcon ? (
              <PremiumIcon name={globalPluginIcon} size={32} />
            ) : (
              <Sparkles className="w-8 h-8 text-muted-foreground" />
            )}
          </div>
          <h3 className="text-lg font-semibold mb-2">No plugins found</h3>
          <p className="text-muted-foreground mb-4">
            {searchQuery
              ? `No plugins match "${searchQuery}"`
              : 'No plugins in this category'}
          </p>
          <Button
            variant="outline"
            onClick={() => {
              setSelectedCategory(ALL_CATEGORIES)
            }}
          >
            Clear Filters
          </Button>
        </div>
      ) : viewMode === 'list' ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {filteredPlugins.map((plugin) => (
            <PluginListRow
              key={plugin.id}
              plugin={plugin}
              icon={globalPluginIcon}
              added={enabledPluginIds.has(plugin.id)}
              adding={enablingId === plugin.id}
              onOpen={() => setSelectedPluginId(plugin.id)}
              onAdd={() => handleEnable(plugin.id, plugin.name)}
            />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
          <AnimatePresence>
            {filteredPlugins.map((plugin, index) => (
              <PluginCard
                key={plugin.id}
                plugin={plugin}
                index={index}
                isEnabled={enabledPluginIds.has(plugin.id)}
                isEnabling={enablingId === plugin.id}
                onEnable={() => handleEnable(plugin.id, plugin.name)}
                onClick={() => setSelectedPluginId(plugin.id)}
                globalIcon={globalPluginIcon}
              />
            ))}
          </AnimatePresence>
        </div>
      )}

      <ListEnd {...catalogue.end} />

      {/* Plugin Detail Modal */}
      <MarketplacePluginDetailModal
        open={!!selectedPluginId}
        pluginId={selectedPluginId}
        onClose={() => setSelectedPluginId(null)}
        isEnabled={selectedPluginId ? enabledPluginIds.has(selectedPluginId) : false}
        isEnabling={selectedPluginId ? enablingId === selectedPluginId : false}
        onEnable={() => {
          if (selectedPluginId && selectedPlugin) {
            handleEnable(selectedPluginId, selectedPlugin.name)
          }
        }}
        onRemove={() => setRemoving(selectedPlugin)}
        isAdmin={isAdmin}
        onApproved={fetchAllPlugins}
      />

      <RemoveFromWorkspace
        kind="plugin"
        name={removing?.name ?? null}
        onClose={() => setRemoving(null)}
        onRemove={async () => { if (removing) await handleRemove(removing.id, removing.name) }}
      />

      {/* GitHub Import Modal (admin only) */}
      {isAdmin && (
        <GitHubImportModal
          open={showImportModal}
          onClose={() => setShowImportModal(false)}
          onImportComplete={fetchAllPlugins}
        />
      )}
    </div>
  )
}

/** The star on a featured plugin, in the grid and in the list. */
function FeaturedMark() {
  return <Star role="img" aria-label={FEATURED_TITLE} className="w-3.5 h-3.5 text-primary flex-shrink-0" />
}

// ===================================================================
// Plugin Card (Grid item)
// ===================================================================

interface PluginListRowProps {
  readonly plugin: PluginSummary
  readonly icon: string | null
  readonly added: boolean
  readonly adding: boolean
  readonly onOpen: () => void
  readonly onAdd: () => void
}

/** A plugin as a row: what it is, and Add when it is not in the workspace yet. */
function PluginListRow({ plugin, icon, added, adding, onOpen, onAdd }: PluginListRowProps) {
  return (
    <Card
      className="glass-card card-glow hover:border-primary/20 transition-all cursor-pointer"
      onClick={onOpen}
    >
      <CardContent className="p-3">
        <div className="flex items-center gap-3">
          {icon ? (
            <PremiumIcon name={icon} size={36} className="shrink-0" />
          ) : (
            <Sparkles className="w-8 h-8 text-primary shrink-0" />
          )}
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-sm truncate">{plugin.name}</span>
              {plugin.is_featured && <FeaturedMark />}
              {plugin.category_name && (
                <Badge variant="outline" className="text-[10px] shrink-0">{plugin.category_name}</Badge>
              )}
            </div>
            <div className="flex items-center gap-2 text-xs text-muted-foreground mt-0.5">
              {plugin.skills_count > 0 && <span>{plugin.skills_count} skills</span>}
              {plugin.skills_count > 0 && <span>&middot;</span>}
              <span>{addedTimes(plugin.enable_count)}</span>
            </div>
          </div>
          {added ? (
            <Badge variant="secondary" className="text-xs shrink-0">
              <CheckCircle className="w-3 h-3 mr-1" />
              {ADDED_LABEL}
            </Badge>
          ) : (
            <Button
              aria-label={addNamed(plugin.name)}
              variant="ghost"
              size="sm"
              className="h-8 w-8 p-0 shrink-0"
              onClick={(e) => { e.stopPropagation(); onAdd() }}
              disabled={adding}
            >
              {adding ? <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" /> : <Download className="w-4 h-4" aria-hidden="true" />}
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

interface PluginCardProps {
  plugin: PluginSummary
  index: number
  isEnabled: boolean
  isEnabling: boolean
  onEnable: () => void
  onClick: () => void
  globalIcon?: string | null
}

export function PluginCard({
  plugin,
  index,
  isEnabled,
  isEnabling,
  onEnable,
  onClick,
  globalIcon,
}: PluginCardProps) {
  const { signedIn } = useMarketplaceAccess() // signed out, the public read has no enable counts
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 20 }}
      transition={{ delay: Math.min(index * 0.05, 0.5) }}
    >
      <Card
        className="glass-card card-glow hover:border-primary/20 transition-all duration-300 cursor-pointer"
        onClick={onClick}
      >
        <CardHeader className="pb-3">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3 flex-1 min-w-0">
              {globalIcon ? (
                <PremiumIcon name={globalIcon} size={40} className="shrink-0" />
              ) : (
                <Sparkles className="w-10 h-10 text-primary shrink-0" />
              )}
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2">
                  <h3 className="font-semibold text-foreground line-clamp-1">
                    {plugin.name}
                  </h3>
                  {plugin.is_featured && <FeaturedMark />}
                </div>
                <p className="text-xs text-muted-foreground">
                  v{plugin.version}
                  {plugin.original_author && (
                    <> &middot; {plugin.original_author}</>
                  )}
                </p>
                <CloudItemBadges kind="plugin" id={plugin.id} className="mt-1" />
              </div>
            </div>
            {plugin.security_status === 'safe' && (
              <StatusBadge size="sm" status="success" className="flex-shrink-0">
                Verified
              </StatusBadge>
            )}
          </div>
        </CardHeader>

        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground line-clamp-2">
            {plugin.description || 'No description available'}
          </p>

          {/* Category + Tags */}
          <div className="flex flex-wrap gap-1.5">
            {plugin.category_name && (
              <StatusBadge size="sm" status="neutral">
                {plugin.category_name}
              </StatusBadge>
            )}
            {(plugin.tags || []).slice(0, 2).map((tag) => (
              <StatusBadge key={tag} size="sm" status="neutral">
                {tag}
              </StatusBadge>
            ))}
          </div>

          {/* Stats Row */}
          <div className="flex items-center gap-4 text-xs text-muted-foreground">
            {plugin.skills_count > 0 && (
              <div className="flex items-center gap-1" title="Skills">
                <Terminal className="w-3 h-3" />
                <span>{plugin.skills_count}</span>
              </div>
            )}
            {plugin.commands_count > 0 && (
              <div className="flex items-center gap-1" title="Commands">
                <Zap className="w-3 h-3" />
                <span>{plugin.commands_count}</span>
              </div>
            )}
            {plugin.agents_count > 0 && (
              <div className="flex items-center gap-1" title="Agents">
                <Cpu className="w-3 h-3" />
                <span>{plugin.agents_count}</span>
              </div>
            )}
            {signedIn && <div className="flex items-center gap-1 ml-auto" title={ADDED_BY_WORKSPACES}>
              <Download className="w-3 h-3" />
              <span>{plugin.enable_count}</span>
            </div>}
          </div>

        </CardContent>
        <Separator />
        <div className="flex items-center justify-between px-6 py-3">
          <Button variant="ghost" size="sm"
            onClick={(e) => { e.stopPropagation(); onClick() }}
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
              onClick={(e) => { e.stopPropagation(); onEnable() }}
              disabled={isEnabling}>
              {isEnabling ? ADDING_LABEL : ADD_LABEL}
            </Button>
          )}
        </div>
      </Card>
    </motion.div>
  )
}
