// Edge-safe Auth.js config: providers + route protection only. No database
// adapter here, so middleware can import this without pulling in MongoDB.
// The full config (adapter, database sessions) lives in src/auth.ts.
//
// Providers are only registered when their env vars exist, and route
// protection is off entirely until real auth is configured — before that
// the app runs in guest mode (see src/lib/env.ts) instead of erroring.
import type { NextAuthConfig } from "next-auth";
import Google from "next-auth/providers/google";
import Resend from "next-auth/providers/resend";
import { authConfigured, emailAuthConfigured, googleAuthConfigured } from "@/lib/env";

const PROTECTED_PREFIXES = ["/dashboard", "/ml", "/ai", "/quiz", "/how", "/topic"];

export const authConfig = {
  providers: [
    // allowDangerousEmailAccountLinking stays at its default (false): a Google
    // account is never auto-linked to an existing magic-link account just
    // because the emails match.
    // Google needs only AUTH_SECRET + client id/secret (JWT sessions when
    // no MongoDB adapter is configured — see src/auth.ts).
    ...(googleAuthConfigured
      ? [
          Google({
            clientId: process.env.AUTH_GOOGLE_ID,
            clientSecret: process.env.AUTH_GOOGLE_SECRET,
          }),
        ]
      : []),
    // Magic links store verification tokens via the adapter, so Resend is
    // only registered when MongoDB is configured too.
    ...(emailAuthConfigured
      ? [
          Resend({
            apiKey: process.env.AUTH_RESEND_KEY,
            from: process.env.EMAIL_FROM,
          }),
        ]
      : []),
  ],
  pages: {
    signIn: "/login",
  },
  callbacks: {
    authorized({ auth, request: { nextUrl } }) {
      if (!authConfigured) return true; // guest mode: nothing is gated
      const isProtected = PROTECTED_PREFIXES.some(
        (prefix) => nextUrl.pathname === prefix || nextUrl.pathname.startsWith(`${prefix}/`),
      );
      if (!isProtected) return true;
      // Returning false redirects to pages.signIn with a callbackUrl.
      return Boolean(auth?.user);
    },
  },
} satisfies NextAuthConfig;
