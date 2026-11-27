import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ExplorerProvider } from "@/lib/explorer-context";
import Header from "@/components/Header";
import Explorer from "@/pages/Explorer";
import Compare from "@/pages/Compare";
import Prospector from "@/pages/Prospector";
import Ops from "@/pages/Ops";
import Doc from "@/pages/Doc";
import Agent from "@/pages/Agent";
import Wiki from "@/pages/Wiki";

export default function App() {
  return (
    <ExplorerProvider>
      <BrowserRouter>
        <div className="mx-auto max-w-[1440px] px-4 pb-10 sm:px-6">
          <Header />
          <Routes>
            <Route path="/" element={<Explorer />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/prospector" element={<Prospector />} />
            <Route path="/agent" element={<Agent />} />
            <Route path="/ops" element={<Ops />} />
            <Route path="/live" element={<Navigate to="/ops" replace />} />
            <Route path="/doc" element={<Doc />} />
            <Route path="/wiki" element={<Navigate to="/wiki/Main_Page" replace />} />
            <Route path="/wiki/*" element={<Wiki />} />
            <Route path="*" element={<Explorer />} />
          </Routes>
        </div>
      </BrowserRouter>
    </ExplorerProvider>
  );
}
