// Server-only: never import this from a client component. It reads
// MONGODB_URI and holds the shared MongoClient for Auth.js + the platform API.
//
// Lazy by design: importing this module must not connect (or throw) so that
// `next build` passes with no env vars set. The connection is opened on first
// actual use, and use without MONGODB_URI fails with a clear error.
import { MongoClient, type Db } from "mongodb";

const DEFAULT_DB_NAME = "concept-atlas";

// Cache on globalThis in dev so hot reloads reuse one client instead of
// leaking a new connection pool per reload.
const globalForMongo = globalThis as typeof globalThis & {
  _mongoClientPromise?: Promise<MongoClient>;
};

let clientPromiseCache: Promise<MongoClient> | undefined;

/** Database name from the MONGODB_URI path, or the default. Safe to call unset. */
export function getDatabaseName(): string {
  const uri = process.env.MONGODB_URI;
  if (!uri) return DEFAULT_DB_NAME;
  try {
    const name = new URL(uri).pathname.replace(/^\//, "");
    return name ? decodeURIComponent(name) : DEFAULT_DB_NAME;
  } catch {
    return DEFAULT_DB_NAME;
  }
}

export function getClientPromise(): Promise<MongoClient> {
  if (process.env.NODE_ENV === "development" && globalForMongo._mongoClientPromise) {
    return globalForMongo._mongoClientPromise;
  }
  if (clientPromiseCache) return clientPromiseCache;

  const uri = process.env.MONGODB_URI;
  if (!uri) {
    throw new Error(
      "MONGODB_URI is not set. Copy .env.example to .env.local and fill in your MongoDB Atlas connection string (see README.md).",
    );
  }

  const promise = new MongoClient(uri).connect();
  clientPromiseCache = promise;
  if (process.env.NODE_ENV === "development") {
    globalForMongo._mongoClientPromise = promise;
  }
  // If connecting fails, drop the cache so a later request can retry instead
  // of reusing a permanently rejected promise.
  promise.catch(() => {
    if (clientPromiseCache === promise) clientPromiseCache = undefined;
    if (globalForMongo._mongoClientPromise === promise) {
      globalForMongo._mongoClientPromise = undefined;
    }
  });
  return promise;
}

// A thenable that only starts connecting when awaited. @auth/mongodb-adapter
// takes a Promise<MongoClient> and awaits it per operation, so handing it this
// keeps NextAuth instantiation (and therefore build) connection-free.
export const clientPromise: Promise<MongoClient> = {
  then<TResult1 = MongoClient, TResult2 = never>(
    onFulfilled?: ((value: MongoClient) => TResult1 | PromiseLike<TResult1>) | null,
    onRejected?: ((reason: unknown) => TResult2 | PromiseLike<TResult2>) | null,
  ): Promise<TResult1 | TResult2> {
    return getClientPromise().then(onFulfilled, onRejected);
  },
} as Promise<MongoClient>;

export async function getDb(): Promise<Db> {
  const client = await getClientPromise();
  return client.db(getDatabaseName());
}
