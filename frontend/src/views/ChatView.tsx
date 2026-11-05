import React, { useState, useRef, useEffect } from "react";
import { Send, Bot, User, BookOpen, AlertCircle, Sparkles, Filter, Check, X, ChevronDown, ChevronUp } from "lucide-react";
import { Candidate, ChatMessage } from "../types";
import { sendChatMessage } from "../api";

interface ChatViewProps {
  candidates: Candidate[];
}

const SAMPLE_PROMPTS = [
  "Quais candidatos falaram sobre o combate ao crime organizado e o que cada um falou?",
  "O que os candidatos propõem para a educação básica e alfabetização?",
  "Quais as propostas para saúde digital e redução de filas no SUS?",
  "O que os planos dizem sobre reforma tributária e equilíbrio fiscal?",
];

export const ChatView: React.FC<ChatViewProps> = ({ candidates }) => {
  const [selectedSlugs, setSelectedSlugs] = useState<string[]>(candidates.map((c) => c.slug));
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputQuery, setInputQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [showFilter, setShowFilter] = useState(false);
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});

  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (selectedSlugs.length === 0 && candidates.length > 0) {
      setSelectedSlugs(candidates.map((c) => c.slug));
    }
  }, [candidates]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const toggleCandidate = (slug: string) => {
    if (selectedSlugs.includes(slug)) {
      setSelectedSlugs(selectedSlugs.filter((s) => s !== slug));
    } else {
      setSelectedSlugs([...selectedSlugs, slug]);
    }
  };

  const selectAll = () => setSelectedSlugs(candidates.map((c) => c.slug));
  const clearAll = () => setSelectedSlugs([]);

  const handleSend = async (textToSend?: string) => {
    const query = (textToSend || inputQuery).trim();
    if (!query || loading) return;

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      content: query,
    };

    setMessages((prev) => [...prev, userMsg]);
    setInputQuery("");
    setLoading(true);

    try {
      const historyPayload = messages.map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const activeCandidates = selectedSlugs.length > 0 ? selectedSlugs : null;
      const res = await sendChatMessage(query, activeCandidates, historyPayload);

      const assistantMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: "",
        rewritten_question: res.rewritten_question !== res.original_question ? res.rewritten_question : undefined,
        abstain: res.abstain,
        abstain_reason: res.abstain_reason,
        verified_statements: res.verified_statements,
        discarded_statements_count: res.discarded_statements_count,
        sources: res.sources,
      };

      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: any) {
      const errorMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: `Ocorreu um erro ao processar sua pergunta: ${err.message || "Falha na conexão com o servidor."}`,
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  };

  const toggleSources = (msgId: string) => {
    setExpandedSources((prev) => ({ ...prev, [msgId]: !prev[msgId] }));
  };

  return (
    <div className="max-w-4xl mx-auto px-4 py-6 flex flex-col h-[calc(100vh-5rem)]">
      {/* Top Filter Bar */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 mb-4 shadow-sm">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-emerald-600" />
            <span className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Filtro de Candidatos ({selectedSlugs.length}/{candidates.length} selecionados)
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={selectAll}
              className="text-xs px-2 py-1 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 transition-colors"
            >
              Todos
            </button>
            <button
              onClick={clearAll}
              className="text-xs px-2 py-1 rounded bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 transition-colors"
            >
              Limpar
            </button>
            <button
              onClick={() => setShowFilter(!showFilter)}
              className="text-xs p-1 text-slate-500 hover:text-slate-700 dark:hover:text-slate-300"
            >
              {showFilter ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {showFilter && (
          <div className="mt-3 pt-3 border-t border-slate-100 dark:border-slate-800 flex flex-wrap gap-1.5 max-h-48 overflow-y-auto">
            {candidates.map((c) => {
              const isSelected = selectedSlugs.includes(c.slug);
              return (
                <button
                  key={c.slug}
                  onClick={() => toggleCandidate(c.slug)}
                  className={`text-xs px-2.5 py-1 rounded-full flex items-center gap-1.5 transition-all ${
                    isSelected
                      ? "bg-emerald-600 text-white font-medium shadow-xs"
                      : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-200"
                  }`}
                >
                  {isSelected ? <Check className="w-3 h-3" /> : <X className="w-3 h-3 opacity-40" />}
                  <span>{c.ballot_name || c.name}</span>
                  <span className="opacity-80 text-[10px]">({c.party_acronym})</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto space-y-4 pr-1">
        {messages.length === 0 ? (
          <div className="text-center py-12 px-4">
            <div className="w-14 h-14 mx-auto rounded-2xl bg-emerald-100 dark:bg-emerald-950 flex items-center justify-center text-emerald-600 dark:text-emerald-400 mb-4 shadow-sm">
              <Bot className="w-8 h-8" />
            </div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white mb-2">
              Consulte os Planos de Governo de 2026
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md mx-auto mb-6">
              Pergunte qualquer tema de política pública. O sistema responde exclusivamente com citações literais comprovadas nos documentos oficiais protocolados no TSE.
            </p>

            <div className="text-left max-w-xl mx-auto">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-amber-500" /> Perguntas frequentes para testar:
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {SAMPLE_PROMPTS.map((prompt, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSend(prompt)}
                    className="p-3 text-left text-xs bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 hover:border-emerald-500 dark:hover:border-emerald-500 rounded-xl transition-all hover:shadow-xs group"
                  >
                    <span className="text-slate-700 dark:text-slate-200 group-hover:text-emerald-600 dark:group-hover:text-emerald-400 font-medium">
                      {prompt}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}
            >
              {msg.role === "assistant" && (
                <div className="w-8 h-8 rounded-lg bg-emerald-600 text-white flex items-center justify-center shrink-0 mt-1 shadow-xs">
                  <Bot className="w-5 h-5" />
                </div>
              )}

              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === "user"
                    ? "bg-slate-900 text-white dark:bg-emerald-600"
                    : "bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-slate-800 dark:text-slate-200 shadow-xs"
                }`}
              >
                {msg.role === "user" ? (
                  <p className="whitespace-pre-wrap">{msg.content}</p>
                ) : (
                  <div>
                    {msg.rewritten_question && (
                      <div className="mb-3 p-2.5 bg-slate-50 dark:bg-slate-800/60 rounded-lg border border-slate-100 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400">
                        <span className="font-semibold text-slate-700 dark:text-slate-300">Consulta Contextualizada: </span>
                        {msg.rewritten_question}
                      </div>
                    )}

                    {msg.abstain ? (
                      <div className="p-3 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-900/50 rounded-xl text-amber-900 dark:text-amber-200 flex items-start gap-2.5">
                        <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
                        <div>
                          <p className="font-semibold text-xs">Abstenção Factual</p>
                          <p className="text-xs mt-0.5">{msg.abstain_reason || "O tema não foi abordado nos planos de governo dos candidatos selecionados."}</p>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-4">
                        {renderStatementsByCandidate(msg.verified_statements || [], candidates)}
                      </div>
                    )}

                    {/* Sources Expander */}
                    {msg.sources && msg.sources.length > 0 && !msg.abstain && (
                      <div className="mt-4 pt-3 border-t border-slate-100 dark:border-slate-800">
                        <button
                          onClick={() => toggleSources(msg.id)}
                          className="flex items-center justify-between w-full text-xs font-semibold text-emerald-700 dark:text-emerald-400 hover:text-emerald-800 transition-colors"
                        >
                          <span className="flex items-center gap-1.5">
                            <BookOpen className="w-3.5 h-3.5" />
                            Fontes Documentais Comprovadas ({msg.sources.length} trechos)
                          </span>
                          {expandedSources[msg.id] ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                        </button>

                        {expandedSources[msg.id] && (
                          <div className="mt-2 space-y-2">
                            {msg.sources.map((src, sIdx) => {
                              const candObj = candidates.find((c) => c.slug === src.candidate);
                              const displayName = candObj?.ballot_name || src.candidate.toUpperCase();
                              return (
                                <div
                                  key={sIdx}
                                  className="p-3 bg-slate-50 dark:bg-slate-800/80 rounded-lg border border-slate-200/70 dark:border-slate-700/60 text-xs"
                                >
                                  <div className="flex items-center justify-between font-semibold text-slate-800 dark:text-slate-200 mb-1">
                                    <span>
                                      [{sIdx + 1}] {displayName} ({candObj?.party_acronym || ""})
                                    </span>
                                    <span className="text-[11px] text-slate-500">Pág. {src.page}</span>
                                  </div>
                                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mb-1.5 italic">
                                    Seção: {src.section || "Diretrizes Gerais"}
                                  </p>
                                  <blockquote className="border-l-2 border-emerald-500 pl-2 text-slate-700 dark:text-slate-300 text-xs italic bg-white/50 dark:bg-slate-900/50 py-1">
                                    "{src.text}"
                                  </blockquote>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {msg.role === "user" && (
                <div className="w-8 h-8 rounded-lg bg-slate-900 dark:bg-slate-700 text-white flex items-center justify-center shrink-0 mt-1">
                  <User className="w-5 h-5" />
                </div>
              )}
            </div>
          ))
        )}

        {loading && (
          <div className="flex gap-3 items-center text-slate-500 text-xs py-2">
            <div className="w-8 h-8 rounded-lg bg-emerald-600 text-white flex items-center justify-center shrink-0 animate-pulse">
              <Bot className="w-5 h-5" />
            </div>
            <div className="flex items-center gap-2">
              <div className="w-2 h-2 rounded-full bg-emerald-500 animate-bounce" />
              <div className="w-2 h-2 rounded-full bg-emerald-500 animate-bounce [animation-delay:0.2s]" />
              <div className="w-2 h-2 rounded-full bg-emerald-500 animate-bounce [animation-delay:0.4s]" />
              <span className="font-medium text-slate-600 dark:text-slate-400">Consultando e verificando citações nos planos oficiais...</span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Input Bar */}
      <div className="mt-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-2 shadow-sm flex items-center gap-2">
        <input
          type="text"
          value={inputQuery}
          onChange={(e) => setInputQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()}
          placeholder="Digite sua dúvida sobre os planos de governo (ex: propostas de saúde)..."
          className="flex-1 bg-transparent border-0 px-3 py-2 text-sm focus:outline-none dark:text-white placeholder:text-slate-400"
          disabled={loading}
        />
        <button
          onClick={() => handleSend()}
          disabled={loading || !inputQuery.trim()}
          className="px-4 py-2 bg-emerald-600 hover:bg-emerald-700 disabled:opacity-40 text-white text-sm font-medium rounded-xl transition-all flex items-center gap-1.5 shadow-sm"
        >
          <span>Enviar</span>
          <Send className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
};

function renderStatementsByCandidate(statements: any[], candidates: Candidate[]) {
  if (!statements || statements.length === 0) return null;

  const grouped: Record<string, any[]> = {};
  for (const stmt of statements) {
    const slug = stmt.candidate || "geral";
    if (!grouped[slug]) grouped[slug] = [];
    grouped[slug].push(stmt);
  }

  return (
    <div className="space-y-3.5">
      {Object.entries(grouped).map(([slug, stmts]) => {
        const cand = candidates.find((c) => c.slug === slug);
        const displayName =
          stmts[0]?.candidate_name ||
          cand?.ballot_name ||
          cand?.name ||
          slug.replace(/-/g, " ").toUpperCase();
        const party = stmts[0]?.party || cand?.party_acronym || "";

        return (
          <div
            key={slug}
            className="p-3.5 bg-slate-50 dark:bg-slate-800/70 rounded-xl border border-slate-200/80 dark:border-slate-700/60"
          >
            <div className="flex items-center gap-2 mb-2 font-bold text-xs text-slate-800 dark:text-slate-100">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              <span>{displayName}</span>
              {party && (
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-100 dark:bg-emerald-950/80 text-emerald-800 dark:text-emerald-300 font-semibold border border-emerald-200 dark:border-emerald-800">
                  {party}
                </span>
              )}
            </div>

            <ul className="space-y-2">
              {stmts.map((stmt, sIdx) => (
                <li key={sIdx} className="flex items-start gap-2 text-xs text-slate-700 dark:text-slate-200">
                  <span className="text-emerald-600 font-bold">•</span>
                  <div>
                    <span>{stmt.text}</span>
                    {stmt.citations && stmt.citations.length > 0 && (
                      <span className="ml-1.5 text-[10px] text-emerald-600 dark:text-emerald-400 font-semibold bg-emerald-50 dark:bg-emerald-950/50 px-1.5 py-0.5 rounded border border-emerald-200 dark:border-emerald-800">
                        {stmt.citations.map((_c: any, cIdx: number) => `[${cIdx + 1}]`).join("")}
                      </span>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </div>
  );
}
