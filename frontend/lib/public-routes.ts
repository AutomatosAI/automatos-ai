/**
 * The web app's public routes: the one list the middleware (middleware.ts, saas and enterprise)
 * and the enterprise session provider both read, so a page served signed out is never sent to
 * sign in by either.
 *
 * Patterns are Clerk's `createRouteMatcher` patterns, kept to two shapes so `isPublicPath` reads
 * them the same way: an exact path, or a prefix followed by `(.*)`.
 */
/**
 * Stateless public routes that never read a session and must not trigger auth probes on arrival
 * (e.g. GET /api/v1/auth/me in EnterpriseSessionProvider).
 */
export const STATELESS_PUBLIC_ROUTES: readonly string[] = [
  // PRD-264 EUAI-10: anyone can check a file for an Automatos AI mark, signed in or not.
  // Segment-bounded (like the theme host's isHostOwned): "/verify(.*)" would also make
  // /verify-email or /verification public.
  "/verify",
  "/verify/(.*)",
  // PRD-266 US-018d: where a pairing QR opens in a phone's browser. It calls nothing and never pairs.
  // The exact path, like /verify: /go, /go/pairing and /gopher stay protected.
  "/go/pair",
  // PRD-261 A-04c: emergency theme recovery page, reachable signed out or during a backend
  // outage without probing /api/v1/auth/me. Exact path: /safe-mode/test and /safe-mode-other stay protected.
  "/safe-mode",
];

export const PUBLIC_ROUTES: readonly string[] = [
  "/sign-in(.*)",
  "/sign-up(.*)",
  // Legacy auth redirect routes. Segment-bounded (like /verify) so /auth and near-misses
  // such as /auth/signin-extra or /auth/signups stay protected.
  "/auth/signin",
  "/auth/signin/(.*)",
  "/auth/signup",
  "/auth/signup/(.*)",
  "/reset-password(.*)",
  "/sso-callback(.*)",
  "/accept-invitation(.*)",
  "/api/webhooks(.*)",
  // PRD-261 A-08b (maintainer OK at D1-g, 18 Oct): an installed theme's files proxy. Its
  // handler authenticates (signed out → 401); auth.protect() would answer a module import()
  // or a <video> range request with a 404 before the handler runs, which reads as a broken
  // theme instead of an expired session.
  "/api/themes/files/(.*)",
  ...STATELESS_PUBLIC_ROUTES,
  // PRD-266 US-018c: the app-association files iOS and Android fetch signed out (Automatos Go's
  // universal links). Exact paths, never /.well-known/(.*). The matcher in middleware.ts already
  // skips assetlinks.json (it has an extension), but the extensionless AASA reaches auth.protect().
  "/.well-known/apple-app-site-association",
  "/.well-known/assetlinks.json",
  // PRD-270 US-270-08a: the Marketplace's shop window, browsed signed out. The exact path: /marketplace/publish and the rest stay protected.
  "/marketplace",
];

const ANY_REST = "(.*)";

/** Whether `path` (a pathname, no query) is one of `PUBLIC_ROUTES`, read as `createRouteMatcher` reads them. */
export function isPublicPath(path: string | null | undefined, routes: readonly string[] = PUBLIC_ROUTES): boolean {
  if (!path) return false;
  return routes.some((pattern) =>
    pattern.endsWith(ANY_REST) ? path.startsWith(pattern.slice(0, -ANY_REST.length)) : path === pattern,
  );
}

/** Whether `path` is a stateless public route that needs no session probe on arrival. */
export function isStatelessPublicPath(path: string | null | undefined): boolean {
  return isPublicPath(path, STATELESS_PUBLIC_ROUTES);
}
