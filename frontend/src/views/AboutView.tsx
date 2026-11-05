import React from "react";
import { ShieldCheck, Cpu, CheckCircle, ExternalLink, Award } from "lucide-react";
import { Candidate } from "../types";

interface AboutViewProps {
  candidates: Candidate[];
}

export const AboutView: React.FC<AboutViewProps> = ({ candidates }) => {
  return (
    <div className="max-w-5xl mx-auto px-4 py-8">
      {/* Hero Banner */}
      <div className="bg-gradient-to-r from-emerald-600 to-green-700 rounded-3xl p-8 sm:p-10 text-white shadow-lg mb-10">
        <div className="flex items-center gap-2 mb-3">
          <Award className="w-5 h-5 text-emerald-200" />
          <span className="text-xs uppercase font-bold tracking-wider text-emerald-100">
            Civic Tech & Engenharia de IA Aberta
          </span>
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight mb-3">
          DemocracIA — Eleições Presidenciais 2026
        </h1>
        <p className="text-emerald-50 text-sm sm:text-base max-w-2xl leading-relaxed">
          O primeiro motor de Inteligência Artificial auditável, com paridade entre candidatos e guardrails de verificação literal sobre 100% dos planos de governo registrados no Tribunal Superior Eleitoral (TSE).
        </p>
      </div>

      {/* Metrics Row */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-10">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-5 rounded-2xl text-center shadow-xs">
          <div className="text-3xl font-black text-emerald-600 mb-1">14</div>
          <div className="text-xs font-semibold text-slate-500 uppercase">Candidatos Oficiais</div>
        </div>
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-5 rounded-2xl text-center shadow-xs">
          <div className="text-3xl font-black text-emerald-600 mb-1">4.843</div>
          <div className="text-xs font-semibold text-slate-500 uppercase">Trechos Indexados</div>
        </div>
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-5 rounded-2xl text-center shadow-xs">
          <div className="text-3xl font-black text-emerald-600 mb-1">16</div>
          <div className="text-xs font-semibold text-slate-500 uppercase">Eixos Temáticos</div>
        </div>
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-5 rounded-2xl text-center shadow-xs">
          <div className="text-3xl font-black text-emerald-600 mb-1">100%</div>
          <div className="text-xs font-semibold text-slate-500 uppercase">Citações Auditadas</div>
        </div>
      </div>

      {/* Pillars */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-12">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-6 rounded-2xl shadow-xs">
          <div className="w-10 h-10 rounded-xl bg-blue-100 dark:bg-blue-950 flex items-center justify-center text-blue-600 mb-4">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-base text-slate-900 dark:text-white mb-2">Neutralidade Rigorosa</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            Sem juízos de valor, adjetivação ou viés partidário. Toda a busca é executada de forma estritamente balanceada por candidato para evitar que documentos mais longos prevaleçam.
          </p>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-6 rounded-2xl shadow-xs">
          <div className="w-10 h-10 rounded-xl bg-purple-100 dark:bg-purple-950 flex items-center justify-center text-purple-600 mb-4">
            <CheckCircle className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-base text-slate-900 dark:text-white mb-2">Guardrails Anti-Alucinação</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            Qualquer frase gerada pelo modelo é auditada por código antes de aparecer na tela. Se o trecho citado não bater com a letra do documento do TSE, a afirmação é descartada.
          </p>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-6 rounded-2xl shadow-xs">
          <div className="w-10 h-10 rounded-xl bg-emerald-100 dark:bg-emerald-950 flex items-center justify-center text-emerald-600 mb-4">
            <Cpu className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-base text-slate-900 dark:text-white mb-2">Engenharia Local & Eficiente</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            Desenvolvido para rodar em hardware local (RTX 4050 6GB) utilizando Ollama (Qwen 2.5 7B), Embeddings BGE-M3 no ChromaDB, busca BM25 e Cross-Encoder Reranker.
          </p>
        </div>
      </div>

      {/* Candidate Grid */}
      <div className="mb-10">
        <h2 className="text-xl font-bold text-slate-900 dark:text-white mb-4">Candidatos Cadastrados no Sistema</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
          {candidates.map((c) => (
            <div
              key={c.slug}
              className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-4 rounded-xl flex flex-col justify-between shadow-xs"
            >
              <div>
                <div className="flex items-center justify-between mb-1">
                  <h4 className="font-bold text-sm text-slate-900 dark:text-white">{c.ballot_name || c.name}</h4>
                  <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                    Nº {c.number || "-"}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mb-0.5">{c.name}</p>
                <p className="text-xs font-semibold text-emerald-600">{c.party} ({c.party_acronym})</p>
              </div>

              {c.source_url && (
                <div className="mt-3 pt-2 border-t border-slate-100 dark:border-slate-800 flex justify-end">
                  <a
                    href={c.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-[11px] font-semibold text-slate-400 hover:text-emerald-600 flex items-center gap-1 transition-colors"
                  >
                    <span>Fonte TSE</span>
                    <ExternalLink className="w-3 h-3" />
                  </a>
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
