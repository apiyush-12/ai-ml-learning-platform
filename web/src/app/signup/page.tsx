// Thin server route: session check + starting path for the platform UI.
// force-dynamic because auth() is read per request (also keeps builds
// passing with no env vars set).
import { redirect } from "next/navigation";
import { auth } from "@/auth";
import { PlatformRoute, safeCallbackUrl } from "@/app/_components/platform-route";
import { authConfigured } from "@/lib/env";

export const dynamic = "force-dynamic";

export default async function Page({
  searchParams,
}: {
  searchParams: Promise<{ callbackUrl?: string | string[] }>;
}) {
  const callbackUrl = safeCallbackUrl((await searchParams).callbackUrl);
  const session = authConfigured ? await auth() : null;
  if (session?.user?.id) redirect(callbackUrl);
  return <PlatformRoute path="/signup" protected={false} callbackUrl={callbackUrl} />;
}
