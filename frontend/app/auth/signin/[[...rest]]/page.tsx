import { redirect } from 'next/navigation'

type SearchParams = Record<string, string | string[] | undefined>

function serializeSearchParams(searchParams: SearchParams): string {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(searchParams)) {
    if (Array.isArray(value)) {
      for (const item of value) {
        query.append(key, item)
      }
    } else if (value !== undefined) {
      query.append(key, value)
    }
  }
  const serialized = query.toString()
  return serialized ? `?${serialized}` : ''
}

// Legacy route. Canonical sign-in URL is `/sign-in`.
export default async function SignInCatchAllPage({
  params,
  searchParams,
}: {
  params: Promise<{ rest?: string[] }>
  searchParams?: Promise<SearchParams>
}) {
  const [{ rest }, resolvedSearchParams] = await Promise.all([
    params,
    searchParams ?? Promise.resolve({} as SearchParams),
  ])
  const suffix = rest?.length ? `/${rest.join('/')}` : ''
  const query = serializeSearchParams(resolvedSearchParams)
  redirect(`/sign-in${suffix}${query}`)
}
