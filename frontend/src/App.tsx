import React, { useState, useEffect } from "react";
import { Navbar, ActiveTab } from "./components/Navbar";
import { Disclaimer } from "./components/Disclaimer";
import { ChatView } from "./views/ChatView";
import { CompareView } from "./views/CompareView";
import { GameView } from "./views/GameView";
import { AboutView } from "./views/AboutView";
import { Candidate } from "./types";
import { fetchCandidates } from "./api";
import { sortByBallotName } from "./candidates";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("chat");
  const [visitedTabs, setVisitedTabs] = useState<ActiveTab[]>(["chat"]);
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const selectTab = (tab: ActiveTab) => {
    setActiveTab(tab);
    setVisitedTabs((prev) => (prev.includes(tab) ? prev : [...prev, tab]));
  };

  useEffect(() => {
    fetchCandidates()
      .then((c) => setCandidates(sortByBallotName(c)))
      .catch((err: unknown) =>
        setLoadError(err instanceof Error ? err.message : "Falha ao carregar candidatos")
      )
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="h-[100dvh] bg-slate-50 dark:bg-slate-950 flex flex-col font-sans transition-colors">
      <div className="shrink-0 z-50">
        <Navbar activeTab={activeTab} onSelectTab={selectTab} />
        <Disclaimer />
      </div>

      <main className="flex-1 min-h-0 overflow-y-auto">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-32 text-slate-600 dark:text-slate-400">
            <div className="w-8 h-8 border-3 border-emerald-600 border-t-transparent rounded-full animate-spin mb-3" />
            <p className="text-sm font-medium">Carregando candidatos...</p>
          </div>
        ) : loadError ? (
          <div className="max-w-xl mx-auto px-4 py-24 text-center text-sm text-rose-700 dark:text-rose-300">
            {loadError}
          </div>
        ) : (
          <>
            {visitedTabs.includes("chat") && (
              <div className={activeTab === "chat" ? "h-full" : "hidden"}>
                <ChatView candidates={candidates} />
              </div>
            )}
            {visitedTabs.includes("compare") && (
              <div className={activeTab === "compare" ? "" : "hidden"}>
                <CompareView candidates={candidates} />
              </div>
            )}
            {visitedTabs.includes("game") && (
              <div className={activeTab === "game" ? "" : "hidden"}>
                <GameView candidates={candidates} />
              </div>
            )}
            {visitedTabs.includes("about") && (
              <div className={activeTab === "about" ? "" : "hidden"}>
                <AboutView candidates={candidates} />
              </div>
            )}
          </>
        )}

        {activeTab !== "chat" && (
          <footer className="border-t border-slate-200 dark:border-slate-800 py-4 text-center text-xs text-slate-600 dark:text-slate-400 bg-white dark:bg-slate-900 transition-colors">
            DemocracIA — projeto independente de código aberto, sem vínculo com o TSE, partidos ou candidaturas.
          </footer>
        )}
      </main>
    </div>
  );
};
