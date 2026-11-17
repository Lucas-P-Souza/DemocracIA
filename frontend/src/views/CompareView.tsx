import React, { useState, useEffect } from "react";
import { GitCompare, BookOpen, AlertCircle, CheckCircle, ChevronDown, ChevronUp } from "lucide-react";
import { Candidate, Theme, ComparisonData } from "../types";
import { fetchThemes, fetchComparison } from "../api";

interface CompareViewProps {
  candidates: Candidate[];
}

export const CompareView: React.FC<CompareViewProps> = ({ candidates }) => {
  const [themes, setThemes] = useState<Theme[]>([]);
  const [selectedThemeId, setSelectedThemeId] = useState<string>("health");
  const [comparisonData, setComparisonData] = useState<ComparisonData | null>(null);
  const [selectedCandidates, setSelectedCandidates] = useState<string[]>(["lula", "flavio-bolsonaro", "zema"]);
  const [loading, setLoading] = useState(false);
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});

  useEffect(() => {
    fetchThemes().then((t) => {
      setThemes(t);
      if (t.length > 0 && !selectedThemeId) {
        setSelectedThemeId(t[0].id);
      }
    }).catch(console.error);
  }, []);

  useEffect(() => {
    if (!selectedThemeId) return;
    setLoading(true);
    fetchComparison(selectedThemeId)
      .then((data) => setComparisonData(data))
      .catch((err) => {
        console.error(err);
        setComparisonData(null);
      })
      .finally(() => setLoading(false));
  }, [selectedThemeId]);

  const toggleCandidate = (slug: string) => {
    if (selectedCandidates.includes(slug)) {
      setSelectedCandidates(selectedCandidates.filter((s) => s !== slug));
    } else {
      setSelectedCandidates([...selectedCandidates, slug]);
    }
  };

  const selectAll = () => setSelectedCandidates(candidates.map((c) => c.slug));
  const clearAll = () => setSelectedCandidates([]);

  const toggleSource = (key: string) => {
    setExpandedSources((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const activeCandidates = comparisonData
    ? selectedCandidates.filter((slug) => slug in comparisonData.candidates)
    : [];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900 dark:text-white flex items-center gap-2">
          <GitCompare className="w-6 h-6 text-emerald-600" /> Comparador Temático Multi-Candidato
        </h1>
        <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
          Compare as propostas oficiais dos candidatos por eixo programático. Todos os dados são auditados por guardrails de verificação literal.
        </p>
      </div>

      {/* Controls Bar */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-8 bg-white dark:bg-slate-900 p-4 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm">
        {/* Theme Picker */}
        <div>
          <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
            1. Selecione o Eixo Temático:
          </label>
          <select
            value={selectedThemeId}
            onChange={(e) => setSelectedThemeId(e.target.value)}
            className="w-full bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-xl px-3 py-2.5 text-sm font-medium text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-emerald-500"
          >
            {themes.map((t) => (
              <option key={t.id} value={t.id}>
                {t.name}
              </option>
            ))}
          </select>
        </div>

        {/* Candidate Selection */}
        <div className="md:col-span-2">
          <div className="flex items-center justify-between mb-2">
            <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500">
              2. Candidatos ({selectedCandidates.length}/{candidates.length}):
            </label>
            <div className="flex items-center gap-1.5 text-xs">
              <button onClick={selectAll} className="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 text-slate-600 dark:text-slate-300">
                Todos
              </button>
              <button onClick={clearAll} className="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 text-slate-600 dark:text-slate-300">
                Limpar
              </button>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto pt-1">
            {candidates.map((c) => {
              const active = selectedCandidates.includes(c.slug);
              return (
                <button
                  key={c.slug}
                  onClick={() => toggleCandidate(c.slug)}
                  className={`text-xs px-2.5 py-1 rounded-full font-medium transition-all ${
                    active
                      ? "bg-slate-900 text-white dark:bg-emerald-600"
                      : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-200"
                  }`}
                >
                  {c.ballot_name || c.name} ({c.party_acronym})
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Comparison Grid */}
      {loading ? (
        <div className="text-center py-20 text-slate-500">
          <div className="w-8 h-8 mx-auto border-3 border-emerald-600 border-t-transparent rounded-full animate-spin mb-3" />
          <p className="text-sm">Carregando comparação temática...</p>
        </div>
      ) : !comparisonData ? (
        <div className="p-8 text-center bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800">
          <p className="text-sm text-slate-600 dark:text-slate-400">Nenhum dado pré-computado encontrado para este tema.</p>
        </div>
      ) : (
        <div>
          <div className="mb-6 p-4 bg-emerald-50/60 dark:bg-emerald-950/20 border border-emerald-200/60 dark:border-emerald-800/40 rounded-2xl">
            <h2 className="text-base font-bold text-emerald-950 dark:text-emerald-300">{comparisonData.theme_name}</h2>
            <p className="text-xs text-emerald-800 dark:text-emerald-400 mt-1">{comparisonData.description}</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {activeCandidates.map((slug) => {
              const candData = comparisonData.candidates[slug];
              const candObj = candidates.find((c) => c.slug === slug);
              const sourceKey = `${selectedThemeId}-${slug}`;
              const isExpanded = !!expandedSources[sourceKey];

              return (
                <div
                  key={slug}
                  className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm flex flex-col justify-between"
                >
                  <div>
                    <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 pb-3 mb-4">
                      <div>
                        <h3 className="font-bold text-base text-slate-900 dark:text-white">
                          {candData.candidate_name || candObj?.ballot_name || slug}
                        </h3>
                        <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                          {candData.party || candObj?.party_acronym || "Oficial"}
                        </span>
                      </div>
                      {candData.covered ? (
                        <span className="flex items-center gap-1 text-[11px] font-semibold text-emerald-600 bg-emerald-50 dark:bg-emerald-950 px-2 py-1 rounded-md">
                          <CheckCircle className="w-3.5 h-3.5" /> Aborda
                        </span>
                      ) : (
                        <span className="flex items-center gap-1 text-[11px] font-semibold text-slate-400 bg-slate-100 dark:bg-slate-800 px-2 py-1 rounded-md">
                          <AlertCircle className="w-3.5 h-3.5" />{" "}
                          {candData.status === "invalid_model_output" ||
                          candData.status === "no_verified_statements"
                            ? "Não verificado"
                            : "Sem proposta encontrada"}
                        </span>
                      )}
                    </div>

                    {!candData.covered ? (
                      <p className="text-xs text-slate-500 italic py-6 text-center">
                        {candData.status_message ||
                          "Nenhuma proposta sobre este eixo foi encontrada no plano."}
                      </p>
                    ) : (
                      <ul className="space-y-3 mb-4">
                        {candData.statements.map((stmt, sIdx) => (
                          <li key={sIdx} className="text-xs leading-relaxed text-slate-700 dark:text-slate-300 flex items-start gap-2">
                            <span className="text-emerald-600 font-bold shrink-0 mt-0.5">•</span>
                            <span>{stmt.text}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>

                  {candData.covered && candData.sources && candData.sources.length > 0 && (
                    <div className="mt-4 pt-3 border-t border-slate-100 dark:border-slate-800">
                      <button
                        onClick={() => toggleSource(sourceKey)}
                        className="flex items-center justify-between w-full text-xs font-semibold text-emerald-700 dark:text-emerald-400 hover:underline"
                      >
                        <span className="flex items-center gap-1.5">
                          <BookOpen className="w-3.5 h-3.5" />
                          Ver {candData.sources.length} trecho(s) do PDF
                        </span>
                        {isExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                      </button>

                      {isExpanded && (
                        <div className="mt-2 space-y-2 max-h-48 overflow-y-auto">
                          {candData.sources.map((src, idx) => (
                            <div key={idx} className="p-2.5 bg-slate-50 dark:bg-slate-800/60 rounded-lg text-[11px]">
                              <p className="font-semibold text-slate-800 dark:text-slate-200 mb-0.5">
                                {src.end_page && src.end_page > src.page
                                  ? `Páginas ${src.page}–${src.end_page}`
                                  : `Página ${src.page}`}{" "}
                                ({src.section || "Diretrizes"})
                              </p>
                              <p className="text-slate-600 dark:text-slate-400 italic">"{src.text}"</p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
