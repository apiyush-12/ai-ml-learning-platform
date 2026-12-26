// Extractive tutor answer engine — answers from platform course content
// only, with no LLM API key required. Shared by the server route
// (/api/platform askTutor) and the client fallback in tutor.tsx.
//
// How it works: weighted keyword retrieval over every built topic
// (title/aliases > tagline > interview Q&A > intuition > dry run/example/
// mistakes), with synonym expansion and a current-topic bonus. The answer
// is then composed tutor-style: direct answer first, step-by-step points
// from the topic's dry run, a concrete example, a common mistake, and
// links to the exact topic pages. When an LLM key is configured the route
// may generate instead, grounded on the same retrieved snippets, and any
// LLM failure falls back to this engine.
import { ALL_CONCEPTS, CONCEPT_BY_ID } from "./data/concepts";
import { CANONICAL, CONTENT, type ConceptContent } from "./data/content";

export interface TutorLink { id: string; title: string }
export interface TutorAnswer {
  answer: string;
  links: TutorLink[];
  /** Top retrieved topic ids, best first (empty when nothing matched). */
  topicIds: string[];
  /** Retrieved course snippets, for optional LLM grounding. */
  context: string;
}

const STOP = new Set([
  "what", "is", "the", "a", "an", "how", "why", "does", "do", "did", "in",
  "of", "to", "and", "or", "explain", "tell", "me", "about", "with", "for",
  "on", "it", "this", "that", "can", "you", "i", "am", "are", "was", "were",
  "be", "by", "at", "as", "if", "so", "than", "then", "when", "where",
  "which", "who", "give", "please", "need", "want", "know", "understand",
  "work", "works", "working", "use", "used", "using", "mean", "means",
  "difference", "different", "between", "vs", "versus", "compare",
]);

// Query term -> extra terms that should also match course content.
const SYNONYMS: Record<string, string[]> = {
  rag: ["retrieval", "augmented", "generation", "chunk", "vector"],
  retrieval: ["rag", "search", "nearest"],
  cosine: ["similarity", "angle", "vector"],
  embedding: ["vector", "semantic"],
  embeddings: ["vector", "semantic"],
  kv: ["key", "value", "cache"],
  cache: ["kv", "reuse"],
  lr: ["learning", "rate"],
  gd: ["gradient", "descent"],
  sgd: ["stochastic", "gradient"],
  llm: ["language", "model"],
  gpt: ["transformer", "decoder"],
  mlp: ["perceptron", "neural"],
  cnn: ["convolution", "image"],
  rnn: ["recurrent", "sequence"],
  lstm: ["recurrent", "gates"],
  overfit: ["overfitting", "generalization"],
  overfitting: ["regularization", "generalization"],
  bagging: ["bootstrap", "random", "forest", "parallel"],
  boosting: ["sequential", "errors", "gradient"],
  l1: ["lasso", "regularization"],
  l2: ["ridge", "regularization"],
  regularization: ["lasso", "ridge", "penalty"],
  attention: ["query", "key", "value"],
  token: ["tokenization", "vocabulary"],
  finetune: ["fine", "tuning", "lora"],
  "fine-tuning": ["lora", "sft"],
  quantization: ["int8", "int4", "bits"],
  backprop: ["backpropagation", "gradient"],
  backpropagation: ["chain", "rule", "gradient"],
  entropy: ["information", "gain", "impurity"],
  gini: ["impurity", "entropy"],
  svm: ["support", "vector", "margin"],
  knn: ["nearest", "neighbors", "distance"],
  pca: ["principal", "component", "variance"],
  auc: ["roc", "curve"],
  roc: ["auc", "threshold"],
  loss: ["cost", "error"],
  optimizer: ["adam", "gradient"],
  epoch: ["iteration", "training"],
  inference: ["generation", "decoding", "latency"],
  hallucination: ["grounding", "rag"],
  agent: ["react", "tools", "planning"],
  prompt: ["prompting", "chain", "thought"],
};

function stem(w: string): string {
  if (w.length > 5 && w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.length > 6 && w.endsWith("ing")) return w.slice(0, -3);
  if (w.length > 5 && w.endsWith("ed")) return w.slice(0, -2);
  if (w.length > 4 && w.endsWith("es")) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss")) return w.slice(0, -1);
  return w;
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/[\s-]+/)
    .filter((w) => w.length > 1)
    .map(stem);
}

interface QueryTerm { term: string; weight: number }

function queryTerms(question: string): QueryTerm[] {
  const raw = question.toLowerCase().replace(/[^a-z0-9\s-]/g, " ").split(/\s+/).filter(Boolean);
  const terms = new Map<string, number>();
  const add = (t: string, w: number) => {
    const s = stem(t);
    if (s.length < 2 || STOP.has(s)) return;
    terms.set(s, Math.max(terms.get(s) ?? 0, w));
  };
  for (const w of raw) {
    add(w, 1);
    for (const syn of SYNONYMS[w] ?? SYNONYMS[stem(w)] ?? []) add(syn, 0.55);
  }
  // Hyphenated/compound forms: "fine-tuning", "kv-cache", "top-k".
  for (const w of raw) if (w.includes("-")) for (const part of w.split("-")) add(part, 0.9);
  return [...terms.entries()].map(([term, weight]) => ({ term, weight }));
}

interface Doc {
  content: ConceptContent;
  title: string;
  moduleId: string;
  titleTokens: Set<string>;
  aliasTokens: Set<string>;
  taglineTokens: Set<string>;
  interviewTokens: Set<string>;
  intuitionTokens: Set<string>;
  bodyTokens: Set<string>;
  titleNorm: string;
}

let docsCache: Doc[] | null = null;
function docs(): Doc[] {
  if (docsCache) return docsCache;
  docsCache = Object.values(CONTENT).map((content) => {
    const concept = CONCEPT_BY_ID.get(content.id);
    const title = concept?.title ?? content.id;
    const aliasTitles = content.aliases
      .map((a) => CONCEPT_BY_ID.get(a)?.title ?? a.replace(/^(ml|ai)-/, "").replace(/-/g, " "))
      .join(" ");
    return {
      content,
      title,
      moduleId: concept?.moduleId ?? "",
      titleTokens: new Set(tokenize(title)),
      aliasTokens: new Set(tokenize(aliasTitles)),
      taglineTokens: new Set(tokenize(content.tagline)),
      interviewTokens: new Set(tokenize(content.interview.map((i) => `${i.q} ${i.a}`).join(" "))),
      intuitionTokens: new Set(tokenize(content.intuition.join(" "))),
      bodyTokens: new Set(tokenize(
        [...content.dryRun, content.example, ...content.mistakes, ...content.math].join(" "),
      )),
      titleNorm: ` ${title.toLowerCase().replace(/[^a-z0-9]+/g, " ")} `,
    };
  });
  return docsCache;
}

export interface Retrieved { doc: Doc; score: number }

export function retrieveTopics(
  question: string,
  currentTopicId?: string | null,
  limit = 4,
): Retrieved[] {
  const terms = queryTerms(question);
  const qNorm = ` ${question.toLowerCase().replace(/[^a-z0-9]+/g, " ")} `;
  const canonicalCurrent = currentTopicId ? CANONICAL[currentTopicId] : undefined;
  const scored: Retrieved[] = [];
  for (const doc of docs()) {
    let score = 0;
    for (const { term, weight } of terms) {
      if (doc.titleTokens.has(term)) score += 9 * weight;
      else if (doc.aliasTokens.has(term)) score += 7 * weight;
      if (doc.taglineTokens.has(term)) score += 3 * weight;
      if (doc.interviewTokens.has(term)) score += 2.5 * weight;
      if (doc.intuitionTokens.has(term)) score += 1.6 * weight;
      if (doc.bodyTokens.has(term)) score += 1 * weight;
    }
    // Exact title phrase in the question ("cosine similarity", "kv cache").
    const titleWords = doc.titleNorm.trim().split(" ").filter((w) => w.length > 2);
    for (let i = 0; i + 1 < titleWords.length; i++) {
      if (qNorm.includes(` ${titleWords[i]} ${titleWords[i + 1]} `)) score += 14;
    }
    if (canonicalCurrent && doc.content.id === canonicalCurrent && score > 0) score += 12;
    if (score > 0) scored.push({ doc, score });
  }
  return scored.sort((a, b) => b.score - a.score).slice(0, limit);
}

function upcomingMatches(question: string): TutorLink[] {
  const terms = queryTerms(question).filter((t) => t.weight >= 1);
  return ALL_CONCEPTS
    .filter((c) => !CANONICAL[c.id])
    .map((c) => {
      const titleTokens = new Set(tokenize(c.title));
      return { c, score: terms.reduce((s, t) => s + (titleTokens.has(t.term) ? 1 : 0), 0) };
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 2)
    .map((x) => ({ id: x.c.id, title: `${x.c.title} (upcoming)` }));
}

// Sentences that talk about the page UI rather than the concept.
const UI_TALK = /\b(drag|slider|below|above|watch it|try the|move the|click|tap|playground|visualization shows|in the viz|the viz)\b/i;

function cleanSentences(paragraphs: string[]): string[] {
  const out: string[] = [];
  for (const p of paragraphs) {
    for (const s of p.split(/(?<=[.!?])\s+/)) {
      const t = s.trim();
      if (t.length < 25 || UI_TALK.test(t)) continue;
      out.push(t);
    }
  }
  return out;
}

function bestSentences(
  paragraphs: string[],
  terms: QueryTerm[],
  count: number,
  exclude: Set<string>,
): string[] {
  const scored = cleanSentences(paragraphs)
    .filter((s) => !exclude.has(s))
    .map((s) => {
      const tokens = new Set(tokenize(s));
      const score = terms.reduce((sum, t) => sum + (tokens.has(t.term) ? t.weight : 0), 0);
      return { s, score };
    })
    .sort((a, b) => b.score - a.score);
  const picked: string[] = [];
  for (const { s } of scored) {
    if (picked.length >= count) break;
    picked.push(s);
    exclude.add(s);
  }
  return picked;
}

function firstSentences(text: string, count: number): string {
  return cleanSentences([text]).slice(0, count).join(" ") || text.trim();
}

function contextOf(retrieved: Retrieved[]): string {
  return retrieved.slice(0, 3).map(({ doc }) => {
    const c = doc.content;
    return [
      `TOPIC: ${doc.title} (${doc.moduleId})`,
      `Summary: ${c.tagline}`,
      ...c.intuition,
      `Dry run: ${c.dryRun.join(" ")}`,
      `Math: ${c.math.join(" ; ")}`,
      `Example: ${c.example}`,
      `Common mistakes: ${c.mistakes.join(" ")}`,
      ...c.interview.map((i) => `Interview Q: ${i.q} A: ${i.a}`),
    ].join("\n");
  }).join("\n\n---\n\n").slice(0, 5800);
}

const GREETING = /^(hi|hello|hey|namaste|good (morning|afternoon|evening))\b/i;
const THANKS = /^(thanks|thank you|thx|great|awesome|nice|ok(ay)?|got it)\b/i;
const WHAT_NEXT = /(what (should|to) (i )?(learn|study|do) next|learn next|study next|weak topics?|revise)/i;
const DIFFERENCE = /(difference|different|vs\.?|versus|compare|compared|better than)/i;
const GENERIC_FOLLOWUP = /^(explain( it| this| that)?( simpler| simply| again)?|give (an? )?example|example( please)?|why\??|how\??|simpler|more detail|elaborate|continue|and then\??)$/i;

export function answerFromContent(
  question: string,
  currentTopicId?: string | null,
): TutorAnswer {
  const q = question.trim();
  const currentCanonical = currentTopicId ? CANONICAL[currentTopicId] : undefined;
  const currentDoc = currentCanonical
    ? docs().find((d) => d.content.id === currentCanonical)
    : undefined;

  if (GREETING.test(q) && q.length < 40) {
    return {
      answer:
        "Hi! Ask me any AI/ML doubt — for example “How does RAG retrieval work with cosine similarity?”, " +
        "“Why does gradient descent need a learning rate?” or “Bagging vs boosting?”. " +
        "I answer from this platform's course content and link the exact topic pages.",
      links: [], topicIds: [], context: "",
    };
  }
  if (THANKS.test(q) && q.length < 40) {
    return {
      answer: "Anytime! Ask the next doubt whenever you're ready — or tap “Quiz me on this topic” to test yourself.",
      links: [], topicIds: [], context: "",
    };
  }
  if (WHAT_NEXT.test(q)) {
    return {
      answer:
        "Use the “What should I learn next?” suggestion below — it checks your weak topics first " +
        "(quiz mistakes and repeated doubts), then your progress in map order, and links the exact next topic.",
      links: [], topicIds: [], context: "",
    };
  }

  // Generic follow-up on the open topic page ("explain simpler", "example?")
  // always means the current topic, whatever weak keyword matches exist.
  let retrieved = retrieveTopics(q, currentTopicId);
  if (currentDoc && GENERIC_FOLLOWUP.test(q)) {
    retrieved = [{ doc: currentDoc, score: 99 }];
  }

  const links: TutorLink[] = retrieved.slice(0, 3).map(({ doc }) => ({
    id: doc.content.id, title: doc.title,
  }));
  const topicIds = retrieved.map(({ doc }) => doc.content.id);
  const context = contextOf(retrieved);

  // Nothing relevant built yet: say so briefly, suggest closest pages.
  const topScore = retrieved[0]?.score ?? 0;
  if (retrieved.length === 0 || topScore < 10) {
    const upcoming = upcomingMatches(q);
    // Only suggest pages whose title actually matches the question —
    // body-text coincidences ("cook", "home") are not "closest topics".
    const titleMatched = retrieved
      .filter(({ doc }) =>
        queryTerms(q).some(
          (t) => t.weight >= 1 && (doc.titleTokens.has(t.term) || doc.aliasTokens.has(t.term)),
        ),
      )
      .slice(0, 3)
      .map(({ doc }) => ({ id: doc.content.id, title: doc.title }));
    const closest = titleMatched.length > 0 ? titleMatched : upcoming;
    return {
      answer:
        "That exact concept isn't covered by a built topic yet, so I don't have course content to answer it properly. " +
        (closest.length > 0
          ? `The closest pages are linked below — start there, or rephrase with the concept name (e.g. “temperature”, “entropy”, “backpropagation”).`
          : "Try naming the concept (e.g. “temperature”, “entropy”, “backpropagation”), or open a topic page and ask from there."),
      links: closest, topicIds, context,
    };
  }

  const terms = queryTerms(q);
  const used = new Set<string>();
  const primary = retrieved[0]!.doc;
  const mentioned = (doc: Doc) =>
    terms.some((t) => t.weight >= 1 && (doc.titleTokens.has(t.term) || doc.aliasTokens.has(t.term)));
  let secondary =
    retrieved[1] && retrieved[1].score >= 8 && mentioned(retrieved[1].doc)
      ? retrieved[1].doc
      : undefined;
  // Difference questions: present topics in the order the user named them.
  let primaryDoc = primary;
  if (DIFFERENCE.test(q) && secondary) {
    const pos = (doc: Doc) => {
      const idx = [...doc.titleTokens, ...doc.aliasTokens]
        .map((t) => q.toLowerCase().indexOf(t))
        .filter((i) => i >= 0);
      return idx.length ? Math.min(...idx) : Number.MAX_SAFE_INTEGER;
    };
    if (pos(secondary) < pos(primaryDoc)) {
      const swap = primaryDoc; primaryDoc = secondary; secondary = swap;
    }
  }
  const pc = primaryDoc.content;
  const parts: string[] = [];

  if (DIFFERENCE.test(q) && secondary) {
    const sc = secondary.content;
    parts.push(
      `Short answer: ${primaryDoc.title} — ${firstSentences(pc.tagline, 1)} ` +
      `${secondary.title} — ${firstSentences(sc.tagline, 1)}`,
    );
    const pPoints = bestSentences(pc.intuition, terms, 2, used);
    const sPoints = bestSentences(sc.intuition, terms, 2, used);
    if (pPoints.length) parts.push(`${primaryDoc.title}:\n${pPoints.map((s) => `• ${s}`).join("\n")}`);
    if (sPoints.length) parts.push(`${secondary.title}:\n${sPoints.map((s) => `• ${s}`).join("\n")}`);
    // An interview answer that directly contrasts them, if one exists.
    const contrast = [...pc.interview, ...sc.interview].find(
      (i) => DIFFERENCE.test(i.q) || DIFFERENCE.test(i.a),
    );
    if (contrast) parts.push(`Interview-ready line: ${contrast.a}`);
    const mistake = bestSentences([...pc.mistakes, ...sc.mistakes], terms, 1, used)[0];
    if (mistake) parts.push(`Watch out: ${mistake}`);
  } else {
    // Direct answer: tagline + best-matching intuition sentence.
    const direct = bestSentences(pc.intuition, terms, 1, used)[0];
    parts.push(direct ? `${firstSentences(pc.tagline, 1)} ${direct}` : firstSentences(pc.tagline, 2));

    // Step-by-step from the dry run (it is already an ordered walkthrough),
    // preferring steps that mention the asked-about terms.
    const steps = pc.dryRun.filter((s) => !UI_TALK.test(s)).slice(0, 5);
    if (steps.length >= 2) {
      parts.push(`Step by step:\n${steps.map((s, i) => `${i + 1}. ${s}`).join("\n")}`);
    } else {
      const more = bestSentences(pc.intuition, terms, 3, used);
      if (more.length) parts.push(more.join(" "));
    }

    // Second topic's key mechanism (e.g. cosine inside a RAG question).
    if (secondary) {
      const key = bestSentences(secondary.content.intuition, terms, 2, used);
      const numeric = secondary.content.dryRun.find((s) => /\d/.test(s) && s.length > 45 && !UI_TALK.test(s));
      const lines = [...key];
      if (numeric && !lines.some((l) => l.includes(numeric.slice(0, 30)))) lines.push(numeric);
      if (lines.length) parts.push(`The ${secondary.title} part: ${lines.join(" ")}`);
    }

    if (pc.math.length > 0 && /\b(formula|equation|math|calculate|compute)\b/i.test(q)) {
      parts.push(`Formula: ${pc.math.join("  ·  ")}`);
    }
    if (pc.example) parts.push(`Example: ${firstSentences(pc.example, 2)}`);
    const mistake = bestSentences(pc.mistakes, terms, 1, used)[0] ?? pc.mistakes[0];
    if (mistake) parts.push(`Watch out: ${mistake}`);
  }

  parts.push("Open the linked topic below for the visualization and mini quiz.");
  const orderedLinks = [primaryDoc, secondary, ...retrieved.map((r) => r.doc)]
    .filter((d): d is Doc => Boolean(d))
    .filter((d, i, arr) => arr.indexOf(d) === i)
    .slice(0, 3)
    .map((d) => ({ id: d.content.id, title: d.title }));
  return { answer: parts.join("\n\n"), links: orderedLinks, topicIds, context };
}
