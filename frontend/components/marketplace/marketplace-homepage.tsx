'use client'

import { useState, useEffect, useCallback, useRef } from 'react'
import { useSearchParams, useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import {
  Download,
  Star,
  Sparkles,
} from 'lucide-react'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Card, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageHeader, SearchInput } from '@/components/shared'
import { MarketplaceAgentsTab } from './marketplace-agents-tab'
import { MarketplacePlaybooksTab } from './marketplace-playbooks-tab'
import { MarketplacePackagesTab } from './marketplace-packages-tab'
import { THEMES_TAB_VALUE } from './themes/tab'
import { CATEGORY_TABS, TAB_ICONS, openedMarketplaceTab } from './category-tabs'
import { marketplaceLink } from './deep-link/deep-link-params'
import { SyncButton } from './cloud/sync-button'
import { CloudItemsLayer } from './cloud/cloud-items-layer'
import { useMarketplaceAccess } from './access/marketplace-access'
import { useMarketplaceTabs } from './marketplace-tab-set'
import {
  ENTERPRISE_VISITOR_EYEBROW,
  ENTERPRISE_VISITOR_LEDE,
  MEMBER_LEDE,
  POPULAR_TITLE,
  VISITOR_EYEBROW,
  VISITOR_LEDE,
} from './public/copy'
import { isEnterprise } from '@/lib/auth-edition'
import { apiClient, getAdminWorkspaceOverride } from '@/lib/api-client'
import { useWorkspace } from '@/hooks/use-workspace'
import { useFeaturedItems, useToggleFeatured } from '@/hooks/use-marketplace-api'
import { useSystemRole } from '@/contexts/role-context'
import { MarketplaceItemModal } from './marketplace-item-modal'
import { AdminWorkspaceSwitcher } from '@/components/analytics/admin-workspace-switcher'
import { FeaturedShowcaseCard } from './featured-showcase-card'
import { marketplaceItemKey, type MarketplaceItemRef } from './marketplace-item-ref'

export interface MarketplaceItem {
  id: number
  type: string
  name: string
  description: string
  creator_name: string | null  // a display name; null when the creator has none
  icon?: string
  category?: string
  tags: string[]
  install_count: number
  is_featured: boolean
  version: string
  metadata: Record<string, any>
  created_at: string
  updated_at: string
}

const DEEP_LINK_TYPES = new Set(['agent', 'recipe'])

interface CapabilitiesTabProps {
  searchQuery: string
  workspaceId: string
  /** The sub-tab a `?tab=plugins` or `?tab=skills` link opens on (openedMarketplaceTab). */
  initialSubTab: string
}

function CapabilitiesTab({ searchQuery, workspaceId, initialSubTab }: CapabilitiesTabProps) {
  const [subTab, setSubTab] = useState(initialSubTab)
  const tabs = useMarketplaceTabs() // signed out on SaaS: the visitor's (PRD-270 §5.7)

  return (
    <div className="space-y-4">
      <Tabs value={subTab} onValueChange={setSubTab}>
        <TabsList>
          <TabsTrigger value="plugins">Plugins</TabsTrigger>
          <TabsTrigger value="skills">Skills</TabsTrigger>
        </TabsList>

        <TabsContent value="plugins" className="mt-4">
          <tabs.Plugins searchQuery={searchQuery} workspaceId={workspaceId} />
        </TabsContent>

        <TabsContent value="skills" className="mt-4">
          <tabs.Skills searchQuery={searchQuery} workspaceId={workspaceId} />
        </TabsContent>
      </Tabs>
    </div>
  )
}

// ── Featured Banner ─────────────────────────────────────────────────

function FeaturedBanner({ items, isAdmin, onItemClick }: { items: MarketplaceItem[]; isAdmin: boolean; onItemClick: (item: MarketplaceItemRef) => void }) {
  const toggleFeatured = useToggleFeatured()
  const { signedIn } = useMarketplaceAccess() // a visitor features nothing: no "feature more" prompt

  if (!items || items.length === 0) return null

  // Pick the top featured item for the hero card, rest for the rail
  const hero = items[0]
  const rail = items.slice(1, 5)

  const formatInstalls = (n: number) => {
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k`
    return n.toString()
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.1 }}
    >
      <div className="flex items-center gap-2 mb-3">
        <Star className="h-5 w-5 text-primary" />
        <h2 className="text-lg font-semibold">Featured</h2>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Hero card — animated Showcase */}
        <div className="lg:col-span-2">
          <FeaturedShowcaseCard
            item={hero}
            isAdmin={isAdmin}
            onItemClick={() => onItemClick(hero)}
            onToggleFeatured={() => toggleFeatured.mutate({ id: hero.id, type: hero.type })}
            toggleDisabled={toggleFeatured.isLoading}
          />
        </div>

        {/* Side rail */}
        <div className="flex flex-col gap-3">
          {rail.map((item) => (
            <Card key={marketplaceItemKey(item)} className="border-border/40 bg-card/50 backdrop-blur-sm hover:border-primary/20 transition-colors cursor-pointer" onClick={() => onItemClick(item)}>
              <CardContent className="p-3 flex items-center gap-3">
                {item.icon && <span className="text-2xl shrink-0">{item.icon}</span>}
                <div className="flex-1 min-w-0">
                  <p className="font-medium text-sm truncate">{item.name}</p>
                  <p className="text-xs text-muted-foreground truncate">{item.description}</p>
                </div>
                <div className="flex items-center gap-1 shrink-0">
                  {isAdmin && (
                    <Button aria-label="Toggle featured"
                      variant="ghost"
                      size="icon"
                      className="h-7 w-7 text-primary/60 hover:text-primary"
                      onClick={(e) => { e.stopPropagation(); toggleFeatured.mutate({ id: item.id, type: item.type }) }}
                      disabled={toggleFeatured.isLoading}
                    >
                      <Star className="h-3 w-3 fill-current" aria-hidden="true" />
                    </Button>
                  )}
                  <span className="text-xs text-muted-foreground">{formatInstalls(item.install_count)}</span>
                </div>
              </CardContent>
            </Card>
          ))}
          {rail.length === 0 && signedIn && (
            <div className="flex-1 flex items-center justify-center text-sm text-muted-foreground p-4">
              Feature more items to fill this section
            </div>
          )}
        </div>
      </div>
    </motion.div>
  )
}

// ── Recommendations Rail ────────────────────────────────────────────

function RecommendationsRail({ items, title, onItemClick }: { items: MarketplaceItem[]; title: string; onItemClick: (item: MarketplaceItemRef) => void }) {
  if (!items || items.length === 0) return null

  const formatInstalls = (n: number) => {
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k`
    return n.toString()
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.2 }}
    >
      <div className="flex items-center gap-2 mb-3">
        <Sparkles className="h-5 w-5 text-[hsl(var(--warning))]" />
        <h2 className="text-lg font-semibold">{title}</h2>
      </div>

      <div className="flex gap-3 overflow-x-auto pb-2 scrollbar-thin">
        {items.map((item) => (
          <Card
            key={marketplaceItemKey(item)}
            className="min-w-[200px] max-w-[220px] shrink-0 border-border/40 bg-card/50 backdrop-blur-sm hover:border-primary/20 transition-colors cursor-pointer"
            onClick={() => onItemClick(item)}
          >
            <CardContent className="p-4">
              <div className="flex items-center gap-2 mb-2">
                {item.icon && <span className="text-2xl">{item.icon}</span>}
                <div className="min-w-0">
                  <p className="font-medium text-sm truncate">{item.name}</p>
                  <p className="text-xs text-muted-foreground">{item.creator_name || 'Unknown'}</p>
                </div>
              </div>
              <p className="text-xs text-muted-foreground line-clamp-2 mb-2">{item.description}</p>
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span className="flex items-center gap-1">
                  <Download className="h-3 w-3" /> {formatInstalls(item.install_count)}
                </span>
                {item.category && (
                  <Badge variant="outline" className="text-[10px] px-1.5 py-0">{item.category}</Badge>
                )}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    </motion.div>
  )
}

// ── Main Page ───────────────────────────────────────────────────────

const SCROLL_FADE_THRESHOLD_PX = 2

function MarketplaceCategoryTabList({ selectedTab }: { selectedTab: string }) {
  const listRef = useRef<HTMLDivElement>(null)
  const [fade, setFade] = useState({ left: false, right: false })

  const updateFade = useCallback(() => {
    const el = listRef.current
    if (!el) return
    const maxScroll = el.scrollWidth - el.clientWidth
    const nextLeft = el.scrollLeft > SCROLL_FADE_THRESHOLD_PX
    const nextRight = maxScroll > SCROLL_FADE_THRESHOLD_PX && el.scrollLeft < maxScroll - SCROLL_FADE_THRESHOLD_PX
    setFade((prev) => (prev.left === nextLeft && prev.right === nextRight ? prev : { left: nextLeft, right: nextRight }))
  }, [])

  useEffect(() => {
    updateFade()
    const el = listRef.current
    if (!el) return
    window.addEventListener('resize', updateFade)
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(updateFade) : null
    observer?.observe(el)
    return () => {
      window.removeEventListener('resize', updateFade)
      observer?.disconnect()
    }
  }, [updateFade])

  useEffect(() => {
    const list = listRef.current
    if (!list) return
    if (list.scrollWidth > list.clientWidth) {
      const active = list.querySelector<HTMLElement>('[role="tab"][data-state="active"]')
      active?.scrollIntoView?.({ block: 'nearest', inline: 'center', behavior: 'smooth' })
    }
    updateFade()
  }, [selectedTab, updateFade])

  return (
    <div className="relative inline-flex max-w-full overflow-hidden rounded-full">
      <TabsList
        ref={listRef}
        aria-label="Marketplace categories"
        onScroll={updateFade}
        className="bg-secondary/50 max-w-full overflow-x-auto scrollbar-hide"
      >
        {CATEGORY_TABS.map((tab) => {
          const Icon = TAB_ICONS[tab.value]
          return (
            <TabsTrigger key={tab.value} value={tab.value} className="flex items-center gap-1.5 shrink-0">
              {Icon && <Icon className="h-4 w-4 shrink-0" />}
              {tab.label}
            </TabsTrigger>
          )
        })}
      </TabsList>
      {fade.left && (
        <div
          aria-hidden="true"
          data-testid="marketplace-tabs-fade-left"
          className="pointer-events-none absolute inset-y-0 left-0 w-10 rounded-l-full bg-gradient-to-r from-background via-background/80 to-transparent"
        />
      )}
      {fade.right && (
        <div
          aria-hidden="true"
          data-testid="marketplace-tabs-fade-right"
          className="pointer-events-none absolute inset-y-0 right-0 w-12 rounded-r-full bg-gradient-to-l from-background via-background/80 to-transparent"
        />
      )}
    </div>
  )
}

function MarketplaceCategoryTabs({ searchQuery, workspaceId }: { searchQuery: string; workspaceId: string }) {
  const searchParams = useSearchParams()
  const [opened] = useState(() => openedMarketplaceTab(searchParams?.get('tab')))
  const [selectedTab, setSelectedTab] = useState(opened.tab)
  const link = marketplaceLink(searchParams)
  const tabs = useMarketplaceTabs()

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.3 }}
    >
      <Tabs value={selectedTab} onValueChange={setSelectedTab} className="space-y-6">
        <MarketplaceCategoryTabList selectedTab={selectedTab} />

        <TabsContent value={THEMES_TAB_VALUE} className="mt-0">
          <tabs.Themes searchQuery={searchQuery} link={link?.tab === THEMES_TAB_VALUE ? link : null} />
        </TabsContent>

        <TabsContent value="packages" className="mt-0">
          <MarketplacePackagesTab searchQuery={searchQuery} />
        </TabsContent>

        <TabsContent value="agents" className="mt-0">
          <MarketplaceAgentsTab searchQuery={searchQuery} />
        </TabsContent>

        <TabsContent value="recipes" className="mt-0">
          <MarketplacePlaybooksTab searchQuery={searchQuery} />
        </TabsContent>

        <TabsContent value="capabilities" className="mt-0">
          <CapabilitiesTab searchQuery={searchQuery} workspaceId={workspaceId} initialSubTab={opened.capability} />
        </TabsContent>
      </Tabs>
    </motion.div>
  )
}

export function MarketplaceHomepage() {
  const { workspaceId } = useWorkspace()
  // AdminWorkspaceSwitcher reads /api/admin/analytics/dashboard (strictly super_admin-only).
  const { isAdmin, isSuperAdmin } = useSystemRole()
  // Signed out on SaaS: the public reads, the visitor's tabs and words (PRD-270 §5.7, one page).
  const { signedIn, source } = useMarketplaceAccess()
  const tabs = useMarketplaceTabs()
  const [searchQuery, setSearchQuery] = useState('')
  const [stats, setStats] = useState({ totalItems: 0, totalInstalls: 0 })
  const { data: featuredItems, isLoading: featuredLoading } = useFeaturedItems(5)

  // Admin override: lets a system admin install to a different workspace.
  // AdminWorkspaceSwitcher mutates a module-level override via setAdminWorkspaceOverride().
  // We mirror it in local state so React re-renders and the effective ID propagates to tabs.
  const [adminOverrideId, setAdminOverrideId] = useState<string | null>(() => {
    const v = getAdminWorkspaceOverride()
    // '__all__' is an analytics-only aggregation; don't use it for install targeting.
    return v && v !== '__all__' ? v : null
  })

  const handleAdminWorkspaceChange = useCallback(() => {
    const v = getAdminWorkspaceOverride()
    setAdminOverrideId(v && v !== '__all__' ? v : null)
  }, [])

  const effectiveWorkspaceId = adminOverrideId || workspaceId || ''

  // Lightweight stats for pills (no StatsBar)
  useEffect(() => {
    apiClient.setCurrentPage('marketplace')
    source.counts()
      .then(setStats)
      .catch((error) => console.warn('[marketplace] the counts could not be read', error))
  }, [source])

  const searchParams = useSearchParams()
  const router = useRouter()
  const [selectedItem, setSelectedItem] = useState<MarketplaceItemRef | null>(null)

  // Deep-link: ?id=N&type=agent|recipe opens the item modal (used by Recommended strip on /assignments)
  useEffect(() => {
    const idParam = searchParams?.get('id')
    const typeParam = searchParams?.get('type')
    if (!idParam || !typeParam || !DEEP_LINK_TYPES.has(typeParam)) return
    const parsed = parseInt(idParam, 10)
    if (!Number.isNaN(parsed)) setSelectedItem({ id: parsed, type: typeParam })
  }, [searchParams])

  const handleCloseModal = useCallback(() => {
    setSelectedItem(null)
    if (searchParams?.get('id')) {
      // Strip ?id=&type= so refresh doesn't re-open
      router.replace('/marketplace')
    }
  }, [router, searchParams])

  // "Recommended for You" signed in; signed out, Popular (the most installed besides the featured)
  const [recItems, setRecItems] = useState<MarketplaceItem[]>([])
  useEffect(() => {
    source.popular((featuredItems as MarketplaceItem[] | undefined) || [])
      .then(setRecItems)
      .catch((error) => console.warn('[marketplace] the recommendations could not be read', error))
  }, [featuredItems, source])

  return (
    <div className="space-y-6">
      {/* ── Storefront Header ───────────────────────────────── */}
      <PageHeader
        title="Community"
        titleAccent="Marketplace"
        eyebrow={signedIn ? 'Workspace · what to install' : isEnterprise ? ENTERPRISE_VISITOR_EYEBROW : VISITOR_EYEBROW}
        lede={signedIn ? MEMBER_LEDE : isEnterprise ? ENTERPRISE_VISITOR_LEDE : VISITOR_LEDE}
        actions={
          <>
            {signedIn && <SyncButton />}
            {isSuperAdmin && (
              <AdminWorkspaceSwitcher onWorkspaceChange={handleAdminWorkspaceChange} />
            )}
            <Badge variant="outline" className="text-xs px-2.5 py-1 border-border">
              {stats.totalItems} items
            </Badge>
            <Badge variant="outline" className="text-xs px-2.5 py-1 border-border">
              <Download className="h-3 w-3 mr-1" />
              {stats.totalInstalls >= 1000
                ? `${(stats.totalInstalls / 1000).toFixed(1)}k`
                : stats.totalInstalls} installs
            </Badge>
          </>
        }
      />

      <div className="max-w-lg">
        <SearchInput
          value={searchQuery}
          onChange={setSearchQuery}
          placeholder="Search the marketplace..."
        />
      </div>

      {/* ── Featured Banner ─────────────────────────────────── */}
      {!featuredLoading && (featuredItems as MarketplaceItem[] | undefined)?.length ? (
        <FeaturedBanner items={featuredItems as MarketplaceItem[]} isAdmin={isAdmin} onItemClick={setSelectedItem} />
      ) : null}

      {/* ── Recommendations Rail ────────────────────────────── */}
      <RecommendationsRail items={recItems} title={signedIn ? 'Recommended for You' : POPULAR_TITLE} onItemClick={setSelectedItem} />

      {/* ── Category Tabs ───────────────────────────────────── */}
      {signedIn && <CloudItemsLayer />}
      <MarketplaceCategoryTabs searchQuery={searchQuery} workspaceId={effectiveWorkspaceId} />

      {/* A ?tab=&item=&add=1 link's detail modal, for every tab but Themes (PRD-270 K22) */}
      <tabs.DeepLink workspaceId={effectiveWorkspaceId} onSearch={setSearchQuery} />

      {/* Item detail modal for featured/recommended clicks */}
      {selectedItem !== null && (
        <MarketplaceItemModal
          itemId={selectedItem.id}
          itemType={selectedItem.type}
          onClose={handleCloseModal}
        />
      )}
    </div>
  )
}
