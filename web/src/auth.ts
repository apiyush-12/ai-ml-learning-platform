// Full Auth.js setup (Node runtime): MongoDB adapter + database sessions.
// Import { auth, signIn, signOut, handlers } from "@/auth" in server code.
import NextAuth from "next-auth";
import { MongoDBAdapter } from "@auth/mongodb-adapter";
import { authConfig } from "@/auth.config";
import { clientPromise, getDatabaseName } from "@/lib/mongodb";
import { mongoConfigured } from "@/lib/env";

export const { handlers, auth, signIn, signOut } = NextAuth({
  ...authConfig,
  // clientPromise is lazy (see src/lib/mongodb.ts): creating the adapter here
  // does not connect, so builds pass without MONGODB_URI. databaseName keeps
  // Auth.js collections (users, accounts, sessions, verification_tokens) in
  // the same database the platform API uses.
  // No MongoDB yet (guest-mode deployment): no adapter, JWT sessions.
  // auth() is not called in that mode; this only keeps construction safe.
  ...(mongoConfigured
    ? { adapter: MongoDBAdapter(clientPromise, { databaseName: getDatabaseName() }) }
    : {}),
  session: { strategy: mongoConfigured ? "database" : "jwt" },
  callbacks: {
    ...authConfig.callbacks,
    session({ session, user }) {
      session.user.id = user.id;
      return session;
    },
  },
});
