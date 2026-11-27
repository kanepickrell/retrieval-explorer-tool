import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import ReactMarkdown from "react-markdown";
import { ArrowLeft, BookOpen, FileText, Network, Target } from "lucide-react";
import { getDocSource, listDocChunks, listDocuments, wikiHref, type DocChunk, type DocSource, type DocumentSummary } from "@/lib/api";
import { useExplorer } from "@/lib/explorer-context";

const KIND: Record<string, string> = {
  chat: "Past chat", file: "Uploaded file", agent: "Agent Hub agent", step: "Workflow step",
  tool: "Agent Hub tool", catalog: "Catalog", person: "User activity",
};

/**
 * /doc?doc=<id>&dataset=<id>: one indexed document, readable. Ping's cards link here,
 * so a surfaced chat opens as the exported copy instead of a chat the viewer can't access.
 */
export default function Doc() {
  const [params] = useSearchParams();
  const doc = params.get("doc") ?? "";
  const { datasetId } = useExplorer();
  const dataset = params.get("dataset") || datasetId;
  const [src, setSrc] = useState<DocSource | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!doc || !dataset) return;
    setSrc(null); setErr(null);
    getDocSource(dataset, doc).then(setSrc).catch((e) => setErr(String(e.message ?? e)));
  }, [doc, dataset]);

  useEffect(() => { if (src) document.title = `${src.title} · Retrieval Explorer`; }, [src]);

  return (
    <main className="mx-auto mt-5 max-w-[900px]">
      <Link to="/live" className="mb-3 inline-flex items-center gap-1 font-mono text-[11px] text-muted hover:text-ink">
        <ArrowLeft size={12} /> Live chime-ins
      </Link>
      {!doc && <div className="card text-sm text-muted">No document given.</div>}
      {err && <div className="card text-sm text-red-400">Couldn't load {doc}: {err}</div>}
      {!src && !err && doc && <div className="card text-sm text-muted">Loading {doc}…</div>}
      {src && (
        <article className="card">
          <div className="mb-1 flex items-center gap-2 caption">
            <FileText size={12} /> {KIND[src.kind] ?? "Document"} · {src.dataset}
          </div>
          <h2 className="font-title text-xl font-semibold">{src.title}</h2>
          <div className="mb-4 flex flex-wrap items-center gap-3 font-mono text-[11px] text-muted">
            {src.doc}
            <Link to={`${wikiHref(src.doc)}?dataset=${encodeURIComponent(src.dataset)}`} className="inline-flex items-center gap-1 text-[var(--lexical)] hover:underline">
              <BookOpen size={11} /> wiki page
            </Link>
          </div>
          <div className="answer-md doc-md text-sm">
            <ReactMarkdown>{src.markdown.replace(/^#\s+.*\n/, "").replace(/\$\\(?:right|long)?arrow\$|\$\\to\$/gi, "→")}</ReactMarkdown>
          </div>
        </article>
      )}
      {src && <IndexPanel dataset={dataset} doc={doc} title={src.title} />}
    </main>
  );
}

/**
 * How the retrieval index holds this document: the gold eval questions that expect it
 * as their answer, and the chunks LightRAG cut it into with the entities each one yielded.
 * (This used to be Prospector's Documents tree; browsing moved to the wiki.)
 */
function IndexPanel({ dataset, doc, title }: { dataset: string; doc: string; title: string }) {
  const { setHighlight } = useExplorer();
  const navigate = useNavigate();
  const [summary, setSummary] = useState<DocumentSummary | null>(null);
  const [chunks, setChunks] = useState<DocChunk[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setSummary(null); setChunks(null); setErr(null);
    listDocuments(dataset).then((ds) => setSummary(ds.find((d) => d.id === doc) ?? null)).catch(() => {});
    listDocChunks(dataset, doc).then(setChunks).catch((e) => setErr(String(e.message ?? e)));
  }, [dataset, doc]);

  const show = (label: string, ids: string[]) => { setHighlight({ label, ids }); navigate("/"); };

  return (
    <section className="card mt-4">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="caption">In the index</h2>
        <span className="font-mono text-[11px] text-muted">
          {chunks ? `${chunks.length} chunk${chunks.length === 1 ? "" : "s"}` : "…"}
          {summary && ` · ${summary.entities.length} entities`}
          {summary && summary.entities.length > 0 && (
            <button className="ml-2 inline-flex items-center gap-1 text-local hover:underline" onClick={() => show(title, summary.entities)}>
              <Network size={11} /> show on graph
            </button>
          )}
        </span>
      </div>
      {summary && summary.gold.length > 0 && (
        <div className="mb-2 rounded-md border border-good/30 bg-good/[0.06] px-2.5 py-1.5 text-xs">
          <div className="mb-0.5 flex items-center gap-1 font-mono text-[10px] uppercase tracking-wide text-good"><Target size={11} /> gold answer for</div>
          {summary.gold.map((g) => (
            <div key={g.id} className="text-muted">
              <span className="font-mono text-[10px] text-muted/70">{g.type.replace("generated_", "gen:") || "eval"} </span>{g.query}
            </div>
          ))}
        </div>
      )}
      {err && <div className="font-mono text-[11px] text-red-400">couldn't load chunks: {err}</div>}
      <div className="flex flex-col gap-1.5">
        {chunks?.map((c) => (
          <div key={c.id} className="rounded-md border border-line bg-surface-2/50 px-2.5 py-1.5">
            <div className="mb-1 flex items-center gap-2 font-mono text-[10px] text-muted">
              <span>chunk {c.order}</span><span>{c.tokens} tokens</span><span>{c.entities.length} entities</span>
              {c.entities.length > 0 && (
                <button className="ml-auto flex items-center gap-1 text-local hover:underline" onClick={() => show(`${title} · chunk ${c.order}`, c.entities)}>
                  <Network size={11} /> show on graph
                </button>
              )}
            </div>
            <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap break-words font-sans text-xs text-ink/90">{c.content}</pre>
            {c.entities.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {c.entities.map((e) => <span key={e} className="rounded border border-line px-1 font-mono text-[10px] text-muted">{e}</span>)}
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
