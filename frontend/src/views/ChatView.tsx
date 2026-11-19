import React, { useState, useRef, useEffect } from "react";
import { Send, Bot, User, BookOpen, AlertCircle, Sparkles, Filter, Check, X, ChevronDown, ChevronUp } from "lucide-react";
import { Candidate, ChatHistoryEntry, ChatMessage, DiscardReason, Statement } from "../types";
import { sendChatMessage } from "../api";
import { displayName } from "../candidates";
import { StatusTag } from "../components/StatusTag";

interface ChatViewProps {
  candidates: Candidate[];
}

const SAMPLE_PROMPTS = [
  "Quais candidatos falaram sobre o combate ao crime organizado e o que cada um falou?",
  "O que os candidatos propõem para a educação básica e alfabetização?",
  "Quais as propostas para saúde digital e redução de filas no SUS?",
  "O que os planos dizem sobre reforma tributária e equilíbrio fiscal?",
];

const MAX_HISTORY_ENTRIES = 10;
const MAX_HISTORY_ENTRY_CHARS = 2000;

const DISCARD_REASON_LABELS: Record<DiscardReason, string> = {
  unverified_citation: "citação não encontrada literalmente no plano",
  unsupported_number: "número ausente do trecho citado",
  unsupported_statement: "afirmação não sustentada pelo trecho citado",
  topic_drift: "fora do tema da pergunta",
  cross_attribution: "atribuída a outro candidato",
  duplicate: "repetida",
  statement_form: "fora do formato neutro de proposta",
  past_action: "ação já realizada, não proposta",
};

function describeDiscards(count: number, reasons: Partial<Record<DiscardReason, number>> = {}): string {
  const details = (Object.keys(DISCARD_REASON_LABELS) as DiscardReason[])
    .filter((reason) => (reasons[reason] ?? 0) > 0)
    .map((reason) => `${reasons[reason]} ${DISCARD_REASON_LABELS[reason]}`);
  const suffix = details.length > 0 ? `: ${details.join("; ")}` : "";
  return `${count} afirmação(ões) gerada(s) pelo modelo foram descartadas na verificação automática${suffix}.`;
}

function summarizeStatements(statements: Statement[]): string {
  return statements.map((stmt) => `${stmt.candidate_name}: ${stmt.text}`).join("\n");
}

function buildHistory(messages: ChatMessage[]): ChatHistoryEntry[] {
  return messages
    .filter((m) => !m.isError && m.content.trim().length > 0)
    .slice(-MAX_HISTORY_ENTRIES)
    .map((m) => ({ role: m.role, content: m.content.slice(0, MAX_HISTORY_ENTRY_CHARS) }));
}

export const ChatView: React.FC<ChatViewProps> = ({ candidates }) => {
  const [selectedSlugs, setSelectedSlugs] = useState<string[]>(() => candidates.map((c) => c.slug));
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputQuery, setInputQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [showFilter, setShowFilter] = useState(false);
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const candidatesBySlug = new Map(candidates.map((c) => [c.slug, c]));
  const noneSelected = selectedSlugs.length === 0;

  useEffect(() => {
    setSelectedSlugs(candidates.map((c) => c.slug));
  }, [candidates]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (!loading) inputRef.current?.focus();
  }, [loading]);

  const toggleCandidate = (slug: string) => {
    setSelectedSlugs((prev) =>
      prev.includes(slug) ? prev.filter((s) => s !== slug) : [...prev, slug]
    );
  };

  const selectAll = () => setSelectedSlugs(candidates.map((c) => c.slug));
  const clearAll = () => setSelectedSlugs([]);

  const handleSend = async (textToSend?: string) => {
    const query = (textToSend || inputQuery).trim();
    if (!query || loading || noneSelected) return;

    const userMsg: ChatMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      content: query,
    };

    const history = buildHistory(messages);
    setMessages((prev) => [...prev, userMsg]);
    setInputQuery("");
    setLoading(true);

    const orderedSelection = candidates.map((c) => c.slug).filter((slug) => selectedSlugs.includes(slug));

    try {
      const res = await sendChatMessage(query, orderedSelection, history);
      const assistantMsg: ChatMessage = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        content: res.abstain ? "" : summarizeStatements(res.verified_statements),
        rewritten_question: res.rewritten_question !== res.original_question ? res.rewritten_question : undefined,
        abstain: res.abstain,
        abstain_reason: res.abstain_reason,
        verified_statements: res.verified_statements,
        discarded_statements_count: res.discarded_statements_count,
        discard_reasons: res.discard_reasons,
        notice: res.notice,
        sources: res.sources,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: unknown) {
      const detail = err instanceof Error ? err.message : "Falha na conexão com o servidor.";
      const errorMsg: ChatMessage = {
        id: `${Date.now()}-error`,
        role: "assistant",
        content: detail,
        isError: true,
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
    <div className="max-w-4xl mx-auto px-4 py-4 sm:py-6 flex flex-col h-full">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 mb-4 shadow-sm">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-emerald-700 dark:text-emerald-400" />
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
              aria-expanded={showFilter || noneSelected}
              aria-label={showFilter ? "Ocultar filtro de candidatos" : "Mostrar filtro de candidatos"}
              className="text-xs p-1 text-slate-600 dark:text-slate-400 hover:text-slate-700 dark:hover:text-slate-300"
            >
              {showFilter ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {(showFilter || noneSelected) && (
          <div className="mt-3 pt-3 border-t border-slate-100 dark:border-slate-800 flex flex-wrap gap-1.5 max-h-48 overflow-y-auto">
            {candidates.map((c) => {
              const isSelected = selectedSlugs.includes(c.slug);
              return (
                <button
                  key={c.slug}
                  onClick={() => toggleCandidate(c.slug)}
                  aria-pressed={isSelected}
                  title={c.status_note || undefined}
                  className={`text-xs px-2.5 py-1 rounded-full flex items-center gap-1.5 transition-all ${
                    isSelected
                      ? "bg-emerald-700 text-white font-medium shadow-xs"
                      : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-200"
                  }`}
                >
                  {isSelected ? <Check className="w-3 h-3" /> : <X className="w-3 h-3 opacity-40" />}
                  <span>{displayName(c)}</span>
                  <span className="opacity-80 text-[10px]">({c.party_acronym})</span>
                  <StatusTag note={c.status_note} />
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div
        role="log"
        aria-live="polite"
        aria-label="Conversa"
        className="flex-1 overflow-y-auto space-y-4 pr-1"
      >
        {messages.length === 0 ? (
          <div className="text-center py-12 px-4">
            <div className="w-14 h-14 mx-auto rounded-2xl bg-emerald-100 dark:bg-emerald-950 flex items-center justify-center text-emerald-700 dark:text-emerald-400 mb-4 shadow-sm">
              <Bot className="w-8 h-8" />
            </div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white mb-2">
              Consulte os Planos de Governo de 2026
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md mx-auto mb-6">
              Pergunte sobre qualquer tema de política pública. Cada afirmação exibida cita um trecho conferido literalmente no plano de governo; quando nada verificável é encontrado, o assistente se abstém.
            </p>

            <div className="text-left max-w-xl mx-auto">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400 mb-3 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-amber-500" /> Exemplos de perguntas:
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {SAMPLE_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    onClick={() => handleSend(prompt)}
                    disabled={loading || noneSelected}
                    className="p-3 text-left text-xs bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 hover:border-emerald-500 dark:hover:border-emerald-500 rounded-xl transition-all hover:shadow-xs group disabled:opacity-50 disabled:cursor-not-allowed"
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
                <div className="w-8 h-8 rounded-lg bg-emerald-700 text-white flex items-center justify-center shrink-0 mt-1 shadow-xs">
                  <Bot className="w-5 h-5" />
                </div>
              )}

              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === "user"
                    ? "bg-slate-900 text-white dark:bg-emerald-700"
                    : "bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-slate-800 dark:text-slate-200 shadow-xs"
                }`}
              >
                {msg.role === "user" ? (
                  <p className="whitespace-pre-wrap">{msg.content}</p>
                ) : msg.isError ? (
                  <div className="p-3 bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-900/50 rounded-xl text-rose-900 dark:text-rose-200 flex items-start gap-2.5">
                    <AlertCircle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
                    <div>
                      <p className="font-semibold text-xs">Não foi possível responder</p>
                      <p className="text-xs mt-0.5">{msg.content}</p>
                    </div>
                  </div>
                ) : (
                  <div>
                    {msg.rewritten_question && (
                      <div className="mb-3 p-2.5 bg-slate-50 dark:bg-slate-800/60 rounded-lg border border-slate-100 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400">
                        <span className="font-semibold text-slate-700 dark:text-slate-300">Consulta contextualizada: </span>
                        {msg.rewritten_question}
                      </div>
                    )}

                    {msg.abstain ? (
                      <div className="p-3 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-900/50 rounded-xl text-amber-900 dark:text-amber-200 flex items-start gap-2.5">
                        <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
                        <div>
                          <p className="font-semibold text-xs">Sem resposta verificável</p>
                          <p className="text-xs mt-0.5">{msg.abstain_reason || "O tema não foi abordado nos planos de governo dos candidatos selecionados."}</p>
                        </div>
                      </div>
                    ) : (
                      <StatementsByCandidate
                        statements={msg.verified_statements || []}
                        candidatesBySlug={candidatesBySlug}
                      />
                    )}

                    {msg.notice && (
                      <p className="mt-3 text-[11px] font-medium text-amber-700 dark:text-amber-300">{msg.notice}</p>
                    )}

                    {!!msg.discarded_statements_count && (
                      <p className="mt-3 text-[11px] text-slate-600 dark:text-slate-400">
                        {describeDiscards(msg.discarded_statements_count, msg.discard_reasons)}
                      </p>
                    )}

                    {msg.sources && msg.sources.length > 0 && !msg.abstain && (
                      <div className="mt-4 pt-3 border-t border-slate-100 dark:border-slate-800">
                        <button
                          onClick={() => toggleSources(msg.id)}
                          aria-expanded={!!expandedSources[msg.id]}
                          className="flex items-center justify-between w-full text-xs font-semibold text-emerald-700 dark:text-emerald-400 hover:text-emerald-800 transition-colors"
                        >
                          <span className="flex items-center gap-1.5">
                            <BookOpen className="w-3.5 h-3.5" />
                            Trechos citados ({msg.sources.length})
                          </span>
                          {expandedSources[msg.id] ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                        </button>

                        {expandedSources[msg.id] && (
                          <div className="mt-2 space-y-2">
                            {msg.sources.map((src, sIdx) => {
                              const candObj = candidatesBySlug.get(src.candidate);
                              return (
                                <div
                                  key={src.chunk_id}
                                  className="p-3 bg-slate-50 dark:bg-slate-800/80 rounded-lg border border-slate-200/70 dark:border-slate-700/60 text-xs"
                                >
                                  <div className="flex items-center justify-between gap-2 font-semibold text-slate-800 dark:text-slate-200 mb-1">
                                    <span className="flex flex-wrap items-center gap-1.5">
                                      <span>
                                        [{sIdx + 1}] {candObj ? displayName(candObj) : src.candidate}
                                        {candObj ? ` (${candObj.party_acronym})` : ""}
                                      </span>
                                      <StatusTag note={candObj?.status_note} />
                                    </span>
                                    <span className="text-[11px] text-slate-600 dark:text-slate-400 shrink-0">Pág. {src.page}</span>
                                  </div>
                                  <p className="text-[11px] text-slate-600 dark:text-slate-400 mb-1.5 italic">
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
          <div role="status" className="flex gap-3 items-center text-slate-600 dark:text-slate-400 text-xs py-2">
            <div className="w-8 h-8 rounded-lg bg-emerald-700 text-white flex items-center justify-center shrink-0 animate-pulse">
              <Bot className="w-5 h-5" />
            </div>
            <div className="flex items-center gap-2">
              <div className="w-2 h-2 rounded-full bg-emerald-500 animate-bounce" />
              <div className="w-2 h-2 rounded-full bg-emerald-500 animate-bounce [animation-delay:0.2s]" />
              <div className="w-2 h-2 rounded-full bg-emerald-500 animate-bounce [animation-delay:0.4s]" />
              <span className="font-medium text-slate-600 dark:text-slate-400">Buscando trechos nos planos e conferindo as citações...</span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {noneSelected && (
        <p className="mt-3 text-xs font-medium text-amber-700 dark:text-amber-300">
          Selecione ao menos um candidato para enviar perguntas.
        </p>
      )}

      <div className="mt-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-2 shadow-sm flex items-center gap-2">
        <label htmlFor="chat-input" className="sr-only">
          Pergunta sobre os planos de governo
        </label>
        <input
          id="chat-input"
          ref={inputRef}
          type="text"
          value={inputQuery}
          maxLength={1000}
          onChange={(e) => setInputQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()}
          placeholder="Digite sua dúvida sobre os planos de governo (ex: propostas de saúde)..."
          className="flex-1 bg-transparent border-0 px-3 py-2 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500 rounded-lg dark:text-white placeholder:text-slate-500"
          disabled={loading}
        />
        <button
          onClick={() => handleSend()}
          disabled={loading || noneSelected || !inputQuery.trim()}
          className="px-4 py-2 bg-emerald-700 hover:bg-emerald-800 disabled:opacity-40 text-white text-sm font-medium rounded-xl transition-all flex items-center gap-1.5 shadow-sm"
        >
          <span>Enviar</span>
          <Send className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
};

interface StatementsByCandidateProps {
  statements: Statement[];
  candidatesBySlug: Map<string, Candidate>;
}

const StatementsByCandidate: React.FC<StatementsByCandidateProps> = ({ statements, candidatesBySlug }) => {
  if (statements.length === 0) return null;

  const grouped = new Map<string, Statement[]>();
  for (const stmt of statements) {
    const group = grouped.get(stmt.candidate);
    if (group) {
      group.push(stmt);
    } else {
      grouped.set(stmt.candidate, [stmt]);
    }
  }

  return (
    <div className="space-y-3.5">
      {Array.from(grouped.entries()).map(([slug, stmts]) => {
        const cand = candidatesBySlug.get(slug);
        const name = stmts[0].candidate_name || (cand ? displayName(cand) : slug);
        const party = stmts[0].party || cand?.party_acronym || "";
        const statusNote = stmts[0].status_note ?? cand?.status_note;

        return (
          <div
            key={slug}
            className="p-3.5 bg-slate-50 dark:bg-slate-800/70 rounded-xl border border-slate-200/80 dark:border-slate-700/60"
          >
            <div className="flex flex-wrap items-center gap-2 mb-2 font-bold text-xs text-slate-800 dark:text-slate-100">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              <span>{name}</span>
              {party && (
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-100 dark:bg-emerald-950/80 text-emerald-800 dark:text-emerald-300 font-semibold border border-emerald-200 dark:border-emerald-800">
                  {party}
                </span>
              )}
              <StatusTag note={statusNote} />
            </div>

            <ul className="space-y-2">
              {stmts.map((stmt, sIdx) => (
                <li key={sIdx} className="flex items-start gap-2 text-xs text-slate-700 dark:text-slate-200">
                  <span className="text-emerald-700 dark:text-emerald-400 font-bold">•</span>
                  <div>
                    <span>{stmt.text}</span>
                    {stmt.citations.length > 0 && (
                      <span className="ml-1.5 text-[10px] text-emerald-700 dark:text-emerald-400 font-semibold bg-emerald-50 dark:bg-emerald-950/50 px-1.5 py-0.5 rounded border border-emerald-200 dark:border-emerald-800">
                        {stmt.citations.map((c) => `[${c.source_index}]`).join("")}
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
};
