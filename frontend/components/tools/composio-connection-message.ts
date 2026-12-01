import type { QueryClient } from '@tanstack/react-query'

/**
 * Shape of the `COMPOSIO_CONNECTED` popup message posted by
 * `app/tools/callback/page.tsx` back to `window.opener`. The callback posts it
 * on BOTH the success and the error/denied path (the PRD-222 inline connect
 * card needs the failure signal), so the app label lives under `app` and the
 * outcome is carried by `connected` / `status`.
 */
export interface ComposioConnectedMessage {
    type?: string
    app?: string
    status?: string
    connectionId?: string
    connected?: boolean
}

export interface ComposioMessageDeps {
    queryClient: Pick<QueryClient, 'invalidateQueries' | 'refetchQueries'>
    /** Clears a spinner the caller keeps itself; the shared connect hook (hooks/use-connect-app.ts) clears its own. */
    setConnectingTool?: (tool: string | null) => void
    toast: (message: string, opts?: { description?: string }) => void
}

/**
 * A COMPOSIO_CONNECTED message is only a success when the payload says so.
 * Treating any such message as success announces a false "Connected!" on a
 * denied/failed OAuth (the callback posts the same message type on failure).
 */
export function isComposioConnectSuccess(data: ComposioConnectedMessage): boolean {
    return data.connected !== false && data.status !== 'error' && data.status !== 'failed'
}

/**
 * React to how a connect came out on the Tools page (a COMPOSIO_CONNECTED
 * message, as hooks/use-connect-app.ts settles it). Success refetches the
 * tool/connection queries, so the app moves to Your apps, and confirms;
 * failure only says so — the window's close poll owns the refetch then.
 */
export async function handleComposioConnectedMessage(
    data: ComposioConnectedMessage,
    { queryClient, setConnectingTool, toast }: ComposioMessageDeps,
): Promise<void> {
    const appLabel = data.app || 'App'

    if (!isComposioConnectSuccess(data)) {
        toast('Connection failed', { description: `${appLabel} didn't connect. Please try again.` })
        return
    }

    setConnectingTool?.(null)
    await queryClient.invalidateQueries({ queryKey: ['tools'] })
    await queryClient.refetchQueries({ queryKey: ['tools'] })
    await queryClient.invalidateQueries({ queryKey: ['composio', 'connections'] })
    toast('Connected!', { description: `${appLabel} is now connected and ready to use.` })
}
