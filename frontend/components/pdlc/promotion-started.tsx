/** What a promotion did, in words, with the pull request to open when there is one. */
import type { AppRollout } from '@/types/pdlc-build'

function sayStarted(envName: string, rollout: AppRollout | null | undefined): string {
  if (rollout === 'deploys_now') return `The connected cluster is putting this build into ${envName} now.`
  return `The promotion to ${envName} is recorded. Automatos did not put the build there itself.`
}

export function PromotionStarted({ envName, rollout, pullRequest }: {
  readonly envName: string
  readonly rollout: AppRollout | null | undefined
  readonly pullRequest: unknown
}) {
  if (typeof pullRequest !== 'string' || !pullRequest.startsWith('https://')) return <>{sayStarted(envName, rollout)}</>
  return (
    <>
      A pull request that puts this build into {envName} was opened. The app changes there when somebody merges it.{' '}
      <a href={pullRequest} target="_blank" rel="noopener noreferrer" className="underline underline-offset-2">
        Open the pull request
      </a>
    </>
  )
}
