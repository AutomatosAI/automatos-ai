/**
 * The blog list's posts, read a page at a time: Load More asks for the next page and
 * keeps the ones on screen. (The server refuses a page of more than 100 posts, so the
 * list never grows one page instead.)
 */
import { useCallback, useMemo } from 'react'
import { useInfiniteQuery } from '@tanstack/react-query'
import { toast } from 'sonner'

import { blogQueryKeys, type BlogListResponse, type BlogPost } from '@/hooks/use-blogs-api'
import { apiClient } from '@/lib/api-client'

export const BLOG_PAGE_SIZE = 20
const FIRST_PAGE = 1
const LOAD_MORE_FAILED = 'Could not load more posts'

function pagePath(status: string | undefined, page: number): string {
  const params = new URLSearchParams({ page: String(page), per_page: String(BLOG_PAGE_SIZE) })
  if (status) params.set('status', status)
  return `/api/blog/posts?${params}`
}

/** Every page's posts once each: a post written between two reads moves the others along, so one can be on two pages. */
export function postsOfPages(pages: ReadonlyArray<BlogListResponse>): BlogPost[] {
  return Array.from(new Map(pages.flatMap((page) => page.posts).map((post) => [post.id, post])).values())
}

/** The posts in `status` (undefined: every status), newest first. */
export function useBlogPostPages(status: string | undefined) {
  const { data, isLoading, isError, error, hasNextPage, isFetchingNextPage, fetchNextPage, refetch } =
    useInfiniteQuery<BlogListResponse, Error>({
      // Under `all`, so every blog change reads the pages again.
      queryKey: [...blogQueryKeys.all, 'pages', status ?? 'all'],
      queryFn: ({ pageParam = FIRST_PAGE }) => apiClient.request<BlogListResponse>(pagePath(status, pageParam as number)),
      getNextPageParam: (last) => (last.page < last.total_pages ? last.page + 1 : undefined),
      staleTime: 15_000,
      refetchInterval: 30_000,
    })
  const pages = data?.pages
  const posts = useMemo(() => postsOfPages(pages ?? []), [pages])

  const loadMore = useCallback(async () => {
    const result = await fetchNextPage()
    if (result.isError) toast.error(result.error?.message || LOAD_MORE_FAILED)
  }, [fetchNextPage])
  const reload = useCallback(() => { void refetch() }, [refetch])

  return {
    posts,
    total: pages?.[pages.length - 1]?.total ?? 0,
    isLoading,
    /** The first read failed: there is nothing to show, which is not the same as no posts. */
    loadFailed: isError && !data,
    error,
    hasMore: !!hasNextPage,
    isLoadingMore: isFetchingNextPage,
    loadMore,
    reload,
  }
}
