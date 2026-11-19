import React, { useState, useEffect, useCallback } from "react";
import { Trophy, HelpCircle, CheckCircle, XCircle, RotateCcw, ArrowRight } from "lucide-react";
import { Candidate, GameAnswer, GameRoundQuestion } from "../types";
import { fetchGameRound, fetchThemes, submitGameAnswer } from "../api";
import { displayName, shuffle } from "../candidates";
import { StatusTag } from "../components/StatusTag";

const QUESTIONS_PER_GAME = 10;

interface GameViewProps {
  candidates: Candidate[];
}

export const GameView: React.FC<GameViewProps> = ({ candidates }) => {
  const [sessionQuestions, setSessionQuestions] = useState<GameRoundQuestion[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [options, setOptions] = useState<string[]>([]);
  const [selectedOption, setSelectedOption] = useState<string | null>(null);
  const [answer, setAnswer] = useState<GameAnswer | null>(null);
  const [answerError, setAnswerError] = useState<string | null>(null);
  const [score, setScore] = useState(0);
  const [isFinished, setIsFinished] = useState(false);
  const [themeNames, setThemeNames] = useState<Record<string, string>>({});
  const [loadError, setLoadError] = useState<string | null>(null);

  const showQuestion = (questions: GameRoundQuestion[], index: number) => {
    setCurrentIndex(index);
    setOptions(shuffle(questions[index].options));
    setSelectedOption(null);
    setAnswer(null);
    setAnswerError(null);
  };

  const startNewGame = useCallback(() => {
    setLoadError(null);
    fetchGameRound(QUESTIONS_PER_GAME)
      .then((questions) => {
        if (questions.length === 0) {
          setLoadError("Nenhuma pergunta disponível no momento.");
          return;
        }
        setSessionQuestions(questions);
        setScore(0);
        setIsFinished(false);
        showQuestion(questions, 0);
      })
      .catch((err: unknown) =>
        setLoadError(err instanceof Error ? err.message : "Falha ao carregar questões do jogo")
      );
  }, []);

  useEffect(() => {
    startNewGame();
  }, [startNewGame]);

  useEffect(() => {
    fetchThemes()
      .then((themes) => setThemeNames(Object.fromEntries(themes.map((t) => [t.id, t.name]))))
      .catch(() => setThemeNames({}));
  }, []);

  const handleSelectOption = (slug: string) => {
    if (selectedOption !== null) return;
    setSelectedOption(slug);
    setAnswerError(null);
    submitGameAnswer(sessionQuestions[currentIndex].id, slug)
      .then((result) => {
        setAnswer(result);
        if (result.correct) {
          setScore((prev) => prev + 1);
        }
      })
      .catch((err: unknown) => {
        setSelectedOption(null);
        setAnswerError(err instanceof Error ? err.message : "Falha ao conferir a resposta");
      });
  };

  const handleNext = () => {
    if (currentIndex + 1 < sessionQuestions.length) {
      showQuestion(sessionQuestions, currentIndex + 1);
    } else {
      setIsFinished(true);
    }
  };

  if (sessionQuestions.length === 0) {
    return (
      <div className="max-w-2xl mx-auto px-4 py-20 text-center">
        <p className="text-slate-600 dark:text-slate-400 text-sm">{loadError || "Carregando perguntas do jogo..."}</p>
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
          <div className="text-5xl font-black text-emerald-700 dark:text-emerald-400 mb-2">{score} / {total}</div>
          <p className="text-xs uppercase tracking-wider font-semibold text-slate-600 dark:text-slate-400">
            Taxa de Acerto: {pct}%
          </p>
        </div>

        {loadError && <p className="text-rose-600 text-sm mb-4">{loadError}</p>}
        <button
          onClick={startNewGame}
          className="px-6 py-3 bg-emerald-700 hover:bg-emerald-800 text-white font-semibold rounded-2xl shadow-sm transition-all flex items-center gap-2 mx-auto"
        >
          <RotateCcw className="w-4 h-4" /> Jogar Novamente
        </button>
      </div>
    );
  }

  const currentQ = sessionQuestions[currentIndex];
  const answered = answer !== null;
  const correctSlug = answer?.correct_candidate.slug;

  return (
    <div className="max-w-2xl mx-auto px-4 py-8">
      <div className="mb-6">
        <div className="flex items-center justify-between text-xs font-semibold text-slate-600 dark:text-slate-400 mb-2">
          <span>Questão {currentIndex + 1} de {sessionQuestions.length}</span>
          <span className="text-emerald-700 dark:text-emerald-400 font-bold">Placar: {score} acertos</span>
        </div>
        <div className="w-full h-2 bg-slate-200 dark:bg-slate-800 rounded-full overflow-hidden">
          <div
            className="h-full bg-emerald-700 transition-all duration-300"
            style={{ width: `${((currentIndex + 1) / sessionQuestions.length) * 100}%` }}
          />
        </div>
      </div>

      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-3xl p-6 sm:p-8 shadow-sm mb-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400 mb-4">
          <HelpCircle className="w-4 h-4 text-emerald-700 dark:text-emerald-400" />
          <span>Tema: {themeNames[currentQ.theme] || currentQ.theme.replace(/_/g, " ")}</span>
        </div>

        <blockquote className="text-base sm:text-lg font-medium leading-relaxed text-slate-800 dark:text-slate-100 italic mb-6 border-l-4 border-emerald-500 pl-4 py-1 whitespace-pre-line">
          "{currentQ.masked_text}"
        </blockquote>

        <p className="text-xs font-semibold text-slate-600 dark:text-slate-400 mb-3">De quem é essa proposta?</p>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {options.map((slug) => {
            const cand = candidates.find((c) => c.slug === slug);
            const isThisSelected = selectedOption === slug;
            const isThisCorrect = answered && slug === correctSlug;

            let buttonStyle = "bg-slate-50 dark:bg-slate-800/80 border-slate-200 dark:border-slate-700 hover:bg-slate-100 text-slate-800 dark:text-slate-200";

            if (answered) {
              if (isThisCorrect) {
                buttonStyle = "bg-emerald-50 dark:bg-emerald-950/80 border-emerald-500 text-emerald-900 dark:text-emerald-200 ring-2 ring-emerald-500";
              } else if (isThisSelected) {
                buttonStyle = "bg-rose-50 dark:bg-rose-950/80 border-rose-500 text-rose-900 dark:text-rose-200";
              } else {
                buttonStyle = "opacity-40 border-slate-200 dark:border-slate-800";
              }
            } else if (isThisSelected) {
              buttonStyle = "bg-slate-100 dark:bg-slate-800 border-emerald-400 text-slate-800 dark:text-slate-200";
            }

            return (
              <button
                key={slug}
                onClick={() => handleSelectOption(slug)}
                disabled={selectedOption !== null}
                aria-pressed={isThisSelected}
                className={`p-4 rounded-2xl border text-left font-semibold text-sm transition-all flex items-center justify-between shadow-xs ${buttonStyle}`}
              >
                <div>
                  <div className="font-bold">{cand ? displayName(cand) : slug}</div>
                  <div className="text-[11px] opacity-70">{cand?.party || cand?.party_acronym}</div>
                  <StatusTag note={cand?.status_note} className="mt-1" />
                </div>
                {isThisCorrect && <CheckCircle className="w-5 h-5 text-emerald-700 dark:text-emerald-400 shrink-0" />}
                {answered && isThisSelected && !isThisCorrect && <XCircle className="w-5 h-5 text-rose-600 shrink-0" />}
              </button>
            );
          })}
        </div>

        <div aria-live="polite">
        {answerError && <p className="mt-4 text-sm text-rose-600">{answerError}</p>}

        {answer && (
          <div className="mt-6 pt-6 border-t border-slate-100 dark:border-slate-800 animate-fadeIn">
            <div className={`p-4 rounded-2xl mb-4 ${answer.correct ? "bg-emerald-50 dark:bg-emerald-950/40 text-emerald-900 dark:text-emerald-200" : "bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200"}`}>
              <p className="font-bold text-sm mb-1 flex flex-wrap items-center gap-1.5">
                <span>
                  {answer.correct ? "Correto!" : "Resposta certa:"} {answer.correct_candidate.name} ({answer.correct_candidate.party})
                </span>
                <StatusTag note={answer.correct_candidate.status_note} />
              </p>
              <p className="text-xs opacity-90">
                Esta proposta consta
                {answer.page !== null && <> na <strong>página {answer.page}</strong></>} do plano de governo protocolado no TSE
                {answer.section && <> (seção: {answer.section})</>}.
              </p>
              <details className="mt-3 text-xs">
                <summary className="cursor-pointer font-semibold">Ver trecho original</summary>
                <p className="mt-2 whitespace-pre-line opacity-90">{answer.original_text}</p>
              </details>
            </div>

            <button
              onClick={handleNext}
              className="w-full py-3 bg-slate-900 hover:bg-slate-800 dark:bg-emerald-700 dark:hover:bg-emerald-800 text-white font-semibold text-sm rounded-xl transition-all flex items-center justify-center gap-2 shadow-sm"
            >
              <span>{currentIndex + 1 === sessionQuestions.length ? "Ver Placar Final" : "Próxima Proposta"}</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        )}
        </div>
      </div>
    </div>
  );
};
