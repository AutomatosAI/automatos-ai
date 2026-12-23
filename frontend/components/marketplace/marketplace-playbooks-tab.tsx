'use client'

import { useState } from 'react'
import { FileText } from 'lucide-react'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useViewMode } from '@/hooks/use-view-mode'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { useSystemRole } from '@/contexts/role-context'
import { useMarketplaceItemPages } from '@/hooks/use-marketplace-api'
import { useInstallPlaybookFromMarketplace } from '@/hooks/use-playbook-api'
import { ViewPlaybookModal } from '@/components/workflows/view-playbook-modal'
import { useMarketplaceAccess } from './access/marketplace-access'
import { PLAYBOOK_TYPE } from './access/public-shapes'
import { ListEnd } from '@/components/shared/list-end'
import { MarketplaceItemModal } from './marketplace-item-modal'
import { NO_ITEM_MATCHES, NO_ITEMS } from './public/copy'
import { VisitorCatalogError } from './public/visitor-catalog-error'
import { PlaybookGridCard, PlaybookListRow } from './marketplace-playbook-cards'
import { addedToast } from './words'

interface MarketplacePlaybooksTabProps {
  searchQuery: string
}

const PLAYBOOKS_TAB = 'recipes'
const PLAYBOOKS_PAGE = 50

export function MarketplacePlaybooksTab({ searchQuery }: MarketplacePlaybooksTabProps) {
  const [viewMode, setViewMode] = useViewMode('mp-recipes')
  const [installingPlaybookId, setInstallingRecipeId] = useState<number | null>(null)
  const [selectedPlaybook, setSelectedRecipe] = useState<any>(null)
  const [showViewModal, setShowViewModal] = useState(false)
  const queryClient = useQueryClient()
  const installMutation = useInstallPlaybookFromMarketplace()
  // Signed out on SaaS: the public reads, and every add goes to sign-in (PRD-270 §5.7).
  const { signedIn, requireSignIn } = useMarketplaceAccess()
  const { data: iconMappings = {} } = useSystemIcons(signedIn)

  // Admin check (same pattern as agents tab)
  // Admin controls follow the backend's system_role (super_admin ⊇ admin), the
  // same gate the admin routes enforce. The local operator is super_admin, so a
  // fresh local install sees Import from GitHub; a Clerk email domain never did.
  const { isAdmin } = useSystemRole()

  const pages = useMarketplaceItemPages({
    queryKey: ['marketplacePlaybooks', searchQuery],
    type: PLAYBOOK_TYPE,
    search: searchQuery || undefined,
    pageSize: PLAYBOOKS_PAGE,
    ...(signedIn ? {} : { retry: false }),
  })
  const { items: recipes, isLoading, isError, isFetching, refetch } = pages

  const handleViewPlaybook = (recipe: any) => {
    setSelectedRecipe(recipe)
    setShowViewModal(true)
  }

  const handleInstall = async (e: React.MouseEvent, recipeId: number) => {
    e.stopPropagation()
    if (requireSignIn(PLAYBOOKS_TAB, recipeId)) return
    setInstallingRecipeId(recipeId)
    try {
      const data = await installMutation.mutateAsync(recipeId)

      const name = recipes.find((recipe: any) => recipe.id === recipeId)?.name
      const added = addedToast('Playbook', name || 'The Playbook')
      toast(added.title, { description: added.description })

      // Show warnings for missing dependencies (e.g., agents not found in marketplace)
      if (data.warnings && data.warnings.length > 0) {
        data.warnings.forEach((warning: string) => {
          toast('Warning', { description: warning })
        })
      }

      // Also invalidate marketplace queries for the new count of adds
      queryClient.invalidateQueries({ queryKey: ['marketplacePlaybooks'] })
    } catch (error: any) {
      toast.error('The Playbook was not added', { description: error?.message || 'Try again in a moment.' })
    } finally {
      setInstallingRecipeId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-end gap-4">
        <ViewToggle value={viewMode} onChange={setViewMode} />
      </div>

      {isLoading ? (
        viewMode === 'list' ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {[...Array(6)].map((_, i) => (
              <div key={i} className="h-16 glass-card animate-pulse rounded-xl" />
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
            {[...Array(8)].map((_, i) => (
              <div key={i} className="h-48 glass-card animate-pulse" />
            ))}
          </div>
        )
      ) : !signedIn && isError ? (
        <VisitorCatalogError subject="Playbooks" retrying={isFetching} onRetry={() => void refetch()} />
      ) : recipes.length === 0 ? (
        <div className="text-center py-12 text-muted-foreground">
          <FileText className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p>{searchQuery ? NO_ITEM_MATCHES : NO_ITEMS}</p>
        </div>
      ) : viewMode === 'list' ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {recipes.map((recipe: any) => (
            <PlaybookListRow key={recipe.id} recipe={recipe} iconMappings={iconMappings} isAdmin={isAdmin}
              installing={installingPlaybookId === recipe.id} onView={handleViewPlaybook} onInstall={handleInstall} />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
          {recipes.map((recipe: any) => (
            <PlaybookGridCard key={recipe.id} recipe={recipe} iconMappings={iconMappings} isAdmin={isAdmin}
              installing={installingPlaybookId === recipe.id} onView={handleViewPlaybook} onInstall={handleInstall} />
          ))}
        </div>
      )}

      <ListEnd shown={recipes.length} total={pages.total} hasMore={pages.hasMore} busy={pages.loadingMore} onMore={() => void pages.showMore()} />

      {/* View Recipe Modal; signed out, the item dialog (its steps aren't public) */}
      {!signedIn && showViewModal && selectedPlaybook && (
        <MarketplaceItemModal itemId={selectedPlaybook.id} itemType={PLAYBOOK_TYPE} onClose={() => setShowViewModal(false)} />
      )}
      <ViewPlaybookModal
        open={signedIn && showViewModal}
        onClose={() => {
          setShowViewModal(false)
          setSelectedRecipe(null)
        }}
        recipe={selectedPlaybook}
        onExecute={(e) => {
          if (selectedPlaybook) {
            handleInstall(e as any, selectedPlaybook.id)
          }
        }}
      />
    </div>
  )
}
