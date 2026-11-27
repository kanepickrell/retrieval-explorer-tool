import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, BookOpen } from "lucide-react";
import { listDocuments, type DocumentSummary } from "@/lib/api";
import { useExplorer } from "@/lib/explorer-context";
import ProspectorTable from "@/components/ProspectorTable";
import FlowStepper from "@/components/FlowStepper";
import SemanticModel from "@/components/semantic/SemanticModel";


export default function Prospector() {
  const { datasets, datasetId, dataset, setDatasetId, reportError } = useExplorer();
  const [docs, setDocs] = useState<DocumentSummary[]>([]);

  useEffect(() => {
    let live = true;
    if (!datasetId) return;
    listDocuments(datasetId)
      .then((d) => live && setDocs(d))
      .catch((e) => { if (live) { setDocs([]); reportError(String(e.message ?? e)); } });
    return () => { live = false; };
  }, [datasetId]);

  return (
    <main className="mt-5 flex flex-col gap-4">
      <FlowStepper active={0} />

      <section className="card">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h2 className="caption">Data sources</h2>
          <Link to="/" className="btn">Query {dataset?.name ?? "dataset"} in Explorer <ArrowRight size={12} /></Link>
        </div>
        <ProspectorTable datasets={datasets} activeId={datasetId}
          onSelect={(id) => { if (datasets.find((d) => d.id === id)?.status === "ready") setDatasetId(id); }} />
      </section>

      {datasetId && <SemanticModel datasetId={datasetId} />}

      <section className="card flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm text-muted">
          {docs.length} documents · browse them as pages organised by this model, with each one's chunks and gold questions on its source page.
        </span>
        <Link to={`/wiki/Special:AllPages?dataset=${encodeURIComponent(datasetId ?? "")}`} className="btn">
          <BookOpen size={12} /> Browse in Wiki
        </Link>
      </section>
    </main>
  );
}
