'use client'

/**
 * PRD-293 US-407 — Test, as today (`POST /api/credentials/{id}/test`): it runs the check, says the result in
 * words under the button, and reads the list again so the state shown is the stored one. A refused or failed
 * request says so; it never shows a result that was not returned.
 */
import { useState } from 'react'
import Link from 'next/link'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { testCredential, type CredentialTestResponse } from '@/lib/api/credentials'

import { EXPIRED_WORD, TESTING, TEST, TEST_WORDS } from './copy'
import { useRefreshCredentials } from './use-credentials'

const TEST_NOT_RUN = 'The test could not be run. Try again in a moment.'

export function testResultLine(result: Pick<CredentialTestResponse, 'success' | 'status' | 'message'>): string {
  if (result.status === 'not_tested') return result.message || TEST_WORDS.not_tested
  if (result.status === 'expired') return result.message ? `${EXPIRED_WORD}: ${result.message}` : EXPIRED_WORD
  const word = result.success ? TEST_WORDS.passed : TEST_WORDS.failed
  return result.message ? `${word}: ${result.message}` : word
}

export function CredentialTest({ id }: { readonly id: number }) {
  const refresh = useRefreshCredentials()
  const save = useInstantSave()
  const [result, setResult] = useState<CredentialTestResponse | null>(null)
  const testing = save.phase === 'saving'
  const run = () => save.run(async () => {
    setResult(await testCredential(id))
    await refresh()
  }, TEST_NOT_RUN)
  const testAtHref = typeof result?.details?.test_at_href === 'string' ? result.details.test_at_href : null
  return (
    <div className="flex flex-col gap-1.5" data-testid={`credential-test-${id}`}>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={testing} onClick={() => { void run() }}>
        {testing && <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />}
        {testing ? TESTING : TEST}
      </Button>
      {result && <p role="status" className="m-0 text-[12.5px] leading-normal text-foreground" data-testid="credential-test-result">{testResultLine(result)}</p>}
      {testAtHref && (
        <Link href={testAtHref} className="text-[12.5px] underline text-muted-foreground hover:text-foreground">
          Test the datasource on Tools &amp; Integrations
        </Link>
      )}
      <RefusedLine save={save} />
    </div>
  )
}
