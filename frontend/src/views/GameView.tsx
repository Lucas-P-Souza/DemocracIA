import React, { useState, useEffect } from "react";
import { Trophy, HelpCircle, CheckCircle, XCircle, RotateCcw, ArrowRight } from "lucide-react";
import { Candidate, GameQuestion } from "../types";
import { fetchGameQuestions, fetchThemes } from "../api";
import { displayName, shuffle } from "../candidates";
import { StatusTag } from "../components/StatusTag";

const QUESTIONS_PER_GAME = 10;
const OPTIONS_PER_QUESTION = 4;

interface GameViewProps {
  candidates: Candidate[];
}

export const GameView: React.FC<GameViewProps> = ({ candidates }) => {
  const [allQuestions, setAllQuestions] = useState<GameQuestion[]>([]);
  const [sessionQuestions, setSessionQuestions] = useState<GameQuestion[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [selectedOption, setSelectedOption] = useState<string | null>(null);
  const [score, setScore] = useState(0);
  const [isFinished, setIsFinished] = useState(false);
  const [options, setOptions] = useState<string[]>([]);
  const [themeNames, setThemeNames] = useState<Record<string, string>>({});
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    fetchGameQuestions()
      .then((questions) => {
        setAllQuestions(questions);
        startNewGame(questions);
      })
      .catch((err: unknown) =>
        setLoadError(err instanceof Error ? err.message : "Falha ao carregar questões do jogo")
      );
  }, [candidates]);

  useEffect(() => {
    fetchThemes()
      .then((themes) => setThemeNames(Object.fromEntries(themes.map((t) => [t.id, t.name]))))
      .catch(() => setThemeNames({}));
  }, []);

  const startNewGame = (questionsPool = allQuestions) => {
    if (questionsPool.length === 0) return;
    const shuffled = shuffle(questionsPool).slice(0, QUESTIONS_PER_GAME);
    setSessionQuestions(shuffled);
    setCurrentIndex(0);
    setSelectedOption(null);
    setScore(0);
    setIsFinished(false);
    generateOptions(shuffled[0]);
  };

  const generateOptions = (currentQ: GameQuestion) => {
    if (!currentQ || candidates.length === 0) return;
    const correct = currentQ.correct_candidate;
    const distractors = shuffle(candidates.filter((c) => c.slug !== correct).map((c) => c.slug)).slice(
      0,
      OPTIONS_PER_QUESTION - 1
    );
    const chosen = new Set([correct, ...distractors]);
    const alphabetical = candidates.filter((c) => chosen.has(c.slug)).map((c) => c.slug);
    setOptions(alphabetical.includes(correct) ? alphabetical : [...alphabetical, correct]);
  };

  const handleSelectOption = (slug: string) => {
    if (selectedOption !== null) return;
    setSelectedOption(slug);
    const currentQ = sessionQuestions[currentIndex];
    if (slug === currentQ.correct_candidate) {
      setScore((prev) => prev + 1);
    }
  };

  const handleNext = () => {
    if (currentIndex + 1 < sessionQuestions.length) {
      const nextIdx = currentIndex + 1;
      setCurrentIndex(nextIdx);
      setSelectedOption(null);
      generateOptions(sessionQuestions[nextIdx]);
    } else {
      setIsFinished(true);
    }
  };

  if (sessionQuestions.length === 0) {
    return (
      <div className="max-w-2xl mx-auto px-4 py-20 text-center">
        <p className="text-slate-500 text-sm">{loadError || "Carregando perguntas do jogo..."}</p>
      </div>
    );
  }

  if (isFinished) {
    const total = sessionQuestions.length;
    const pct = Math.round((score / total) * 100);

    return (
      <div className="max-w-xl mx-auto px-4 py-16 text-center">
        <div className="w-16 h-16 mx-auto rounded-3xl bg-amber-100 dark:bg-amber-950 flex items-center justify-center text-amber-600 mb-6 shadow-md">
          <Trophy className="w-8 h-8" />
        </div>
        <h2 className="text-3xl font-extrabold text-slate-900 dark:text-white mb-2">Partida Concluída!</h2>
        <p className="text-slate-600 dark:text-slate-400 text-sm mb-6">
          Você adivinhou a autoria das propostas sem os nomes e partidos originais.
        </p>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-3xl p-6 mb-8 shadow-sm">
          <div className="text-5xl font-black text-emerald-600 mb-2">{score} / {total}</div>
          <p className="text-xs uppercase tracking-wider font-semibold text-slate-400">
            Taxa de Acerto: {pct}%
          </p>
        </div>

        <button
          onClick={() => startNewGame()}
          className="px-6 py-3 bg-emerald-600 hover:bg-emerald-700 text-white font-semibold rounded-2xl shadow-sm transition-all flex items-center gap-2 mx-auto"
        >
          <RotateCcw className="w-4 h-4" /> Jogar Novamente
        </button>
      </div>
    );
  }

  const currentQ = sessionQuestions[currentIndex];
  const answered = selectedOption !== null;
  const isCorrect = selectedOption === currentQ.correct_candidate;
  const correctCandidateObj = candidates.find((c) => c.slug === currentQ.correct_candidate);

  return (
    <div className="max-w-2xl mx-auto px-4 py-8">
      <div className="mb-6">
        <div className="flex items-center justify-between text-xs font-semibold text-slate-500 mb-2">
          <span>Questão {currentIndex + 1} de {sessionQuestions.length}</span>
          <span className="text-emerald-600 font-bold">Placar: {score} acertos</span>
        </div>
        <div className="w-full h-2 bg-slate-200 dark:bg-slate-800 rounded-full overflow-hidden">
          <div
            className="h-full bg-emerald-600 transition-all duration-300"
            style={{ width: `${((currentIndex + 1) / sessionQuestions.length) * 100}%` }}
          />
        </div>
      </div>

      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-3xl p-6 sm:p-8 shadow-sm mb-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-4">
          <HelpCircle className="w-4 h-4 text-emerald-600" />
          <span>Tema: {themeNames[currentQ.theme] || currentQ.theme.replace(/_/g, " ")}</span>
        </div>

        <blockquote className="text-base sm:text-lg font-medium leading-relaxed text-slate-800 dark:text-slate-100 italic mb-6 border-l-4 border-emerald-500 pl-4 py-1">
          "{currentQ.masked_text}"
        </blockquote>

        <p className="text-xs font-semibold text-slate-500 mb-3">De quem é essa proposta?</p>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {options.map((slug) => {
            const cand = candidates.find((c) => c.slug === slug);
            const isThisSelected = selectedOption === slug;
            const isThisCorrect = slug === currentQ.correct_candidate;

            let buttonStyle = "bg-slate-50 dark:bg-slate-800/80 border-slate-200 dark:border-slate-700 hover:bg-slate-100 text-slate-800 dark:text-slate-200";

            if (answered) {
              if (isThisCorrect) {
                buttonStyle = "bg-emerald-50 dark:bg-emerald-950/80 border-emerald-500 text-emerald-900 dark:text-emerald-200 ring-2 ring-emerald-500";
              } else if (isThisSelected) {
                buttonStyle = "bg-rose-50 dark:bg-rose-950/80 border-rose-500 text-rose-900 dark:text-rose-200";
              } else {
                buttonStyle = "opacity-40 border-slate-200 dark:border-slate-800";
              }
            }

            return (
              <button
                key={slug}
                onClick={() => handleSelectOption(slug)}
                disabled={answered}
                className={`p-4 rounded-2xl border text-left font-semibold text-sm transition-all flex items-center justify-between shadow-xs ${buttonStyle}`}
              >
                <div>
                  <div className="font-bold">{cand ? displayName(cand) : slug}</div>
                  <div className="text-[11px] opacity-70">{cand?.party || cand?.party_acronym}</div>
                  <StatusTag note={cand?.status_note} className="mt-1" />
                </div>
                {answered && isThisCorrect && <CheckCircle className="w-5 h-5 text-emerald-600 shrink-0" />}
                {answered && isThisSelected && !isThisCorrect && <XCircle className="w-5 h-5 text-rose-600 shrink-0" />}
              </button>
            );
          })}
        </div>

        {answered && (
          <div className="mt-6 pt-6 border-t border-slate-100 dark:border-slate-800 animate-fadeIn">
            <div className={`p-4 rounded-2xl mb-4 ${isCorrect ? "bg-emerald-50 dark:bg-emerald-950/40 text-emerald-900 dark:text-emerald-200" : "bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200"}`}>
              <p className="font-bold text-sm mb-1 flex flex-wrap items-center gap-1.5">
                <span>
                  {isCorrect ? "Correto!" : "Resposta certa:"}{" "}
                  {correctCandidateObj ? displayName(correctCandidateObj) : currentQ.correct_candidate}
                  {correctCandidateObj ? ` (${correctCandidateObj.party_acronym})` : ""}
                </span>
                <StatusTag note={correctCandidateObj?.status_note} />
              </p>
              <p className="text-xs opacity-90">
                Esta proposta consta na <strong>página {currentQ.source.page}</strong> do plano de governo protocolado no TSE.
              </p>
            </div>

            <button
              onClick={handleNext}
              className="w-full py-3 bg-slate-900 hover:bg-slate-800 dark:bg-emerald-600 dark:hover:bg-emerald-700 text-white font-semibold text-sm rounded-xl transition-all flex items-center justify-center gap-2 shadow-sm"
            >
              <span>{currentIndex + 1 === sessionQuestions.length ? "Ver Placar Final" : "Próxima Proposta"}</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
