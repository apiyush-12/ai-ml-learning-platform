// Shared server-component shell for every platform route.
//
// The interactive UI lives in src/platform/ (ported frontend). Each Next.js
// route is a thin server component that resolves the session here and hands
// the client app its starting path, so deep links, refreshes, and the login
// redirect all behave like a real multi-page app while the platform keeps
// its own internal navigation.
import { redirect } from "next/navigation";
import { auth } from "@/auth";
import { PlatformApp } from "@/platform/App";
import {
  authConfigured,
  emailAuthConfigured,
  googleAuthConfigured,
  missingGoogleEnv,
  mongoConfigured,
} from "@/lib/env";

export interface PlatformUser {
  id: string;
  name: string;
  email: string;
  image: string | null;
}

/** Only local paths are valid post-login destinations (no open redirects). */
export function safeCallbackUrl(value: string | string[] | undefined): string {
  const url = Array.isArray(value) ? value[0] : value;
  if (url && url.startsWith("/") && !url.startsWith("//")) return url;
  return "/dashboard";
}

export async function PlatformRoute({
  path,
  protected: isProtected,
  callbackUrl,
}: {
  path: string;
  protected: boolean;
  callbackUrl?: string;
}) {
  // Guest mode: never call auth() without configuration (it would throw
  // on a missing AUTH_SECRET). The client app renders a guest user and
  // stores learner data in localStorage. Google-only mode (no MongoDB)
  // still resolves a real session here via the JWT cookie.
  const session = authConfigured ? await auth() : null;
  const sessionUser = session?.user;

  // Server-side re-verification: middleware only saw a cookie (database
  // sessions can't be checked on the edge), so this is the real gate.
  if (authConfigured && isProtected && !sessionUser?.id) {
    redirect(`/login?callbackUrl=${encodeURIComponent(path)}`);
  }

  const user: PlatformUser | null = sessionUser?.id
    ? {
        id: sessionUser.id,
        name: sessionUser.name ?? "",
        email: sessionUser.email ?? "",
        image: sessionUser.image ?? null,
      }
    : null;

  return (
    <PlatformApp
      user={user}
      initialPath={path}
      callbackUrl={callbackUrl}
      authConfigured={authConfigured}
      googleConfigured={googleAuthConfigured}
      emailConfigured={emailAuthConfigured}
      mongoConfigured={mongoConfigured}
      missingAuthEnv={missingGoogleEnv}
    />
  );
}
