import { NextResponse } from "next/server";
import { handlers } from "@/auth";
import { authConfigured, missingAuthEnv } from "@/lib/env";

// The MongoDB adapter needs the Node runtime (not edge).
export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function notConfigured() {
  return NextResponse.json(
    {
      error:
        "Real sign-in is not configured in this deployment yet. Set " +
        missingAuthEnv.join(", ") +
        " in Vercel env vars (see README). Guest mode works without them.",
    },
    { status: 503 },
  );
}

export const GET = authConfigured ? handlers.GET : notConfigured;
export const POST = authConfigured ? handlers.POST : notConfigured;
