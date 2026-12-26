// Full Auth.js setup (Node runtime).
// Import { auth, signIn, signOut, handlers } from "@/auth" in server code.
//
// Two modes, chosen by env presence (see src/lib/env.ts):
// - Google-only (AUTH_SECRET + AUTH_GOOGLE_ID + AUTH_GOOGLE_SECRET):
//   no adapter, JWT sessions. Real Google sign-in with zero database.
// - With MONGODB_URI: MongoDB adapter + database sessions, per-user data
//   in MongoDB, and Resend magic links if those vars are also set.
import NextAuth from "next-auth";
import { MongoDBAdapter } from "@auth/mongodb-adapter";
import { authConfig } from "@/auth.config";
import { clientPromise, getDatabaseName } from "@/lib/mongodb";
import { authConfigured, mongoConfigured } from "@/lib/env";

// Adapter only when Mongo is present AND some sign-in method can actually
// run; otherwise JWT sessions keep construction safe in guest mode, where
// auth() is never called.
const useAdapter = mongoConfigured && authConfigured;

export const { handlers, auth, signIn, signOut } = NextAuth({
  ...authConfig,
  // clientPromise is lazy (see src/lib/mongodb.ts): creating the adapter here
  // does not connect, so builds pass without MONGODB_URI. databaseName keeps
  // Auth.js collections (users, accounts, sessions, verification_tokens) in
  // the same database the platform API uses.
  ...(useAdapter
    ? { adapter: MongoDBAdapter(clientPromise, { databaseName: getDatabaseName() }) }
    : {}),
  session: { strategy: useAdapter ? "database" : "jwt" },
  callbacks: {
    ...authConfig.callbacks,
    // JWT mode: persist the provider subject so session.user.id is stable
    // across requests (it is the Google account id).
    jwt({ token, user }) {
      if (user?.id) token.id = user.id;
      return token;
    },
    session({ session, token, user }) {
      // Database sessions pass `user`; JWT sessions pass `token` instead.
      // name/email/image are populated by Auth.js in both modes.
      session.user.id = user?.id ?? token?.id ?? token?.sub ?? "";
      return session;
    },
  },
});
