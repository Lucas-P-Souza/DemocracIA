import React, { useEffect, useState } from "react";
import { Scale, Cpu, CheckCircle, ExternalLink, BookOpen } from "lucide-react";
import { Candidate, Stats } from "../types";
import { fetchStats } from "../api";
import { displayName } from "../candidates";
import { StatusTag } from "../components/StatusTag";

interface AboutViewProps {
  candidates: Candidate[];
}

const numberFormat = new Intl.NumberFormat("pt-BR");

export const AboutView: React.FC<AboutViewProps> = ({ candidates }) => {
  const [stats, setStats] = useState<Stats | null>(null);
  const [statsError, setStatsError] = useState<string | null>(null);

  useEffect(() => {
    fetchStats()
      .then(setStats)
      .catch((err: unknown) =>
        setStatsError(err instanceof Error ? err.message : "Falha ao carregar estatísticas")
      );
  }, []);

  const metrics: { label: string; value: number | undefined }[] = [
    { label: "Candidatos", value: stats?.candidates },
    { label: "Trechos indexados", value: stats?.indexed_chunks },
    { label: "Eixos no comparador", value: stats?.comparison_themes },
    { label: "Perguntas no jogo", value: stats?.game_questions },
  ];

  return (
    <div className="max-w-5xl mx-auto px-4 py-8">
      <div className="bg-gradient-to-r from-emerald-600 to-green-700 rounded-3xl p-8 sm:p-10 text-white shadow-lg mb-10">
        <div className="flex items-center gap-2 mb-3">
          <BookOpen className="w-5 h-5 text-emerald-200" />
          <span className="text-xs uppercase font-bold tracking-wider text-emerald-100">
            Projeto independente e de código aberto
          </span>
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight mb-3">
          DemocracIA — Eleições Presidenciais 2026
        </h1>
        <p className="text-emerald-50 text-sm sm:text-base max-w-2xl leading-relaxed">
          Consulta aos planos de governo protocolados pelos candidatos no Tribunal Superior Eleitoral (TSE). As respostas são geradas por IA e cada afirmação exibida traz o trecho do plano em que se baseia, para que você possa conferir. O projeto não tem vínculo com o TSE, partidos ou candidaturas.
        </p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-4">
        {metrics.map((metric) => (
          <div
            key={metric.label}
            className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-5 rounded-2xl text-center shadow-xs"
          >
            <div className="text-3xl font-black text-emerald-700 dark:text-emerald-400 mb-1">
              {metric.value === undefined ? "–" : numberFormat.format(metric.value)}
            </div>
            <div className="text-xs font-semibold text-slate-600 dark:text-slate-400 uppercase">{metric.label}</div>
          </div>
        ))}
      </div>
      {statsError && <p className="text-xs text-rose-600 mb-6">{statsError}</p>}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-8 mb-12">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-6 rounded-2xl shadow-xs">
          <div className="w-10 h-10 rounded-xl bg-blue-100 dark:bg-blue-950 flex items-center justify-center text-blue-600 mb-4">
            <Scale className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-base text-slate-900 dark:text-white mb-2">Tratamento igual entre candidatos</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            A busca é feita separadamente em cada plano, com o mesmo número de trechos por candidato, para que documentos mais longos não dominem as respostas. Nas listas, os candidatos aparecem em ordem alfabética do nome de urna; no jogo, as alternativas são sorteadas. A ferramenta não emite opinião nem recomenda voto.
          </p>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-6 rounded-2xl shadow-xs">
          <div className="w-10 h-10 rounded-xl bg-purple-100 dark:bg-purple-950 flex items-center justify-center text-purple-600 mb-4">
            <CheckCircle className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-base text-slate-900 dark:text-white mb-2">Citações conferidas no texto</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            Cada afirmação gerada precisa citar um trecho que é conferido literalmente no plano (correspondência exata após normalizar maiúsculas, acentos, espaços e formatação). Números precisam aparecer no trecho citado. Afirmações sem respaldo são descartadas e, quando nada verificável é encontrado, o assistente se abstém. Isso reduz erros, mas não substitui a leitura da fonte.
          </p>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-6 rounded-2xl shadow-xs">
          <div className="w-10 h-10 rounded-xl bg-emerald-100 dark:bg-emerald-950 flex items-center justify-center text-emerald-700 dark:text-emerald-400 mb-4">
            <Cpu className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-base text-slate-900 dark:text-white mb-2">Execução local</h3>
          <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
            Modelos de código aberto executados localmente via Ollama
            {stats ? ` (chat: ${stats.chat_model}; comparador: ${stats.comparator_model})` : ""}, com busca híbrida (embeddings
            {stats ? ` ${stats.embed_model}` : ""} no ChromaDB e BM25) e reordenação por cross-encoder
            {stats ? ` ${stats.rerank_model}` : ""}.
          </p>
        </div>
      </div>

      <div className="mb-10">
        <h2 className="text-xl font-bold text-slate-900 dark:text-white mb-4">Candidatos</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
          {candidates.map((c) => (
            <div
              key={c.slug}
              className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-4 rounded-xl flex flex-col justify-between shadow-xs"
            >
              <div>
                <div className="flex items-center justify-between mb-1">
                  <h4 className="font-bold text-sm text-slate-900 dark:text-white">{displayName(c)}</h4>
                  <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                    Nº {c.number ?? "-"}
                  </span>
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-400 mb-0.5">{c.name}</p>
                <p className="text-xs font-semibold text-emerald-700 dark:text-emerald-400">
                  {c.party} ({c.party_acronym})
                </p>
                <StatusTag note={c.status_note} className="mt-2" />
              </div>

              {c.source_url && (
                <div className="mt-3 pt-2 border-t border-slate-100 dark:border-slate-800 flex justify-end">
                  <a
                    href={c.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-[11px] font-semibold text-slate-600 dark:text-slate-400 hover:text-emerald-700 flex items-center gap-1 transition-colors"
                  >
                    <span>Plano de governo no TSE</span>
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
