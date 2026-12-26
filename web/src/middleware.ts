import NextAuth from "next-auth";
import { NextResponse } from "next/server";
import { authConfig } from "@/auth.config";
import { authConfigured } from "@/lib/env";

// Guest-mode deployments (no auth env vars) skip Auth.js entirely —
// constructing/running it without AUTH_SECRET would error, and nothing
// is gated until real sign-in is configured.
const { auth } = NextAuth(authConfig);

export const middleware = authConfigured ? auth : () => NextResponse.next();

export const config = {
  matcher: [
    "/dashboard/:path*",
    "/ml/:path*",
    "/ai/:path*",
    "/quiz/:path*",
    "/how/:path*",
    "/topic/:path*",
  ],
};
