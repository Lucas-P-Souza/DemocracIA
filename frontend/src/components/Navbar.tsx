import React from "react";
import { MessageSquare, GitCompare, Trophy, Info, ShieldCheck } from "lucide-react";

export type ActiveTab = "chat" | "compare" | "game" | "about";

interface NavbarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
}

export const Navbar: React.FC<NavbarProps> = ({ activeTab, onSelectTab }) => {
  const navItems = [
    { id: "chat" as ActiveTab, label: "Chatbot", icon: MessageSquare },
    { id: "compare" as ActiveTab, label: "Comparador Temático", icon: GitCompare },
    { id: "game" as ActiveTab, label: "Jogo de Propostas", icon: Trophy },
    { id: "about" as ActiveTab, label: "Sobre o Projeto", icon: Info },
  ];

  return (
    <header className="bg-white/80 dark:bg-slate-900/80 backdrop-blur-md border-b border-slate-200 dark:border-slate-800 transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          <button
            type="button"
            className="flex items-center gap-3 text-left rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500"
            onClick={() => onSelectTab("chat")}
            aria-label="DemocracIA, ir para o chatbot"
          >
            <div
              className="w-10 h-10 rounded-xl bg-gradient-to-tr from-emerald-700 to-emerald-600 flex items-center justify-center text-white shadow-md shadow-emerald-500/20"
              aria-hidden="true"
            >
              <ShieldCheck className="w-6 h-6" />
            </div>
            <div>
              <span className="font-bold text-xl tracking-tight text-slate-900 dark:text-white">DemocracIA</span>
              <p className="text-xs text-slate-600 dark:text-slate-400">Planos de governo 2026 com citações verificáveis</p>
            </div>
          </button>

          <nav aria-label="Principal" className="flex items-center gap-1 sm:gap-2">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectTab(item.id)}
                  aria-label={item.label}
                  aria-current={isActive ? "page" : undefined}
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-all ${
                    isActive
                      ? "bg-slate-900 text-white dark:bg-emerald-700 dark:text-white shadow-sm"
                      : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
                  }`}
                >
                  <Icon className="w-4 h-4" aria-hidden="true" />
                  <span className="hidden md:inline">{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </div>
    </header>
  );
};
