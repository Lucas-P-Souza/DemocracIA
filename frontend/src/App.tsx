import React, { useState, useEffect } from "react";
import { Navbar, ActiveTab } from "./components/Navbar";
import { ChatView } from "./views/ChatView";
import { CompareView } from "./views/CompareView";
import { GameView } from "./views/GameView";
import { AboutView } from "./views/AboutView";
import { Candidate } from "./types";
import { fetchCandidates } from "./api";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("chat");
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchCandidates()
      .then((c) => setCandidates(c))
      .catch((err) => console.error("Erro ao carregar candidatos:", err))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 flex flex-col font-sans transition-colors">
      <Navbar activeTab={activeTab} onSelectTab={setActiveTab} />

      <main className="flex-1">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-32 text-slate-500">
            <div className="w-8 h-8 border-3 border-emerald-600 border-t-transparent rounded-full animate-spin mb-3" />
            <p className="text-sm font-medium">Carregando dados eleitorais oficiais...</p>
          </div>
        ) : (
          <>
            {activeTab === "chat" && <ChatView candidates={candidates} />}
            {activeTab === "compare" && <CompareView candidates={candidates} />}
            {activeTab === "game" && <GameView candidates={candidates} />}
            {activeTab === "about" && <AboutView candidates={candidates} />}
          </>
        )}
      </main>

      <footer className="border-t border-slate-200 dark:border-slate-800 py-4 text-center text-xs text-slate-500 dark:text-slate-400 bg-white dark:bg-slate-900 transition-colors">
        DemocracIA © 2026 — Ferramenta Cívica de Código Aberto baseada estritamente em dados do TSE.
      </footer>
    </div>
  );
};
