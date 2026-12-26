// Thin server route: session check + starting path for the platform UI.
// force-dynamic because auth() is read per request (also keeps builds
// passing with no env vars set).
import { PlatformRoute } from "@/app/_components/platform-route";

export const dynamic = "force-dynamic";

export default async function Page({
  params,
}: {
  params: Promise<{ track: string; section: string }>;
}) {
  const { track, section } = await params;
  return <PlatformRoute path={`/quiz/${track}/${section}`} protected />;
}
