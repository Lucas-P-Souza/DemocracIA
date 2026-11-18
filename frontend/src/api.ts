import {
  Candidate,
  ChatHistoryEntry,
  ChatResponse,
  ComparisonData,
  GameAnswer,
  GameRoundQuestion,
  Stats,
  Theme,
} from "./types";

const API_BASE = "/api";
const DEFAULT_TIMEOUT_MS = 15_000;
// Must exceed the server's chat_request_budget_seconds plus one in-flight Ollama call
// (two attempts of ollama_timeout_seconds), so the server answers before the client aborts.
const CHAT_TIMEOUT_MS = 300_000;

async function requestJson<T>(
  path: string,
  fallbackError: string,
  init: RequestInit = {},
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}${path}`, { ...init, signal: controller.signal });
    if (!res.ok) {
      const body: { detail?: unknown } = await res.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : fallbackError);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      const seconds = Math.round(timeoutMs / 1000);
      throw new Error(
        `O servidor não respondeu em ${seconds} segundos. Tente novamente em instantes ou reduza o número de candidatos selecionados.`
      );
    }
    if (err instanceof TypeError) {
      throw new Error("Não foi possível conectar ao servidor. Verifique se a API está em execução.");
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export function fetchCandidates(): Promise<Candidate[]> {
  return requestJson<Candidate[]>("/candidates", "Falha ao carregar candidatos");
}

export function sendChatMessage(
  question: string,
  candidates: string[],
  history: ChatHistoryEntry[]
): Promise<ChatResponse> {
  return requestJson<ChatResponse>(
    "/chat",
    "Erro ao consultar o assistente",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, candidates, history }),
    },
    CHAT_TIMEOUT_MS
  );
}

export function fetchThemes(): Promise<Theme[]> {
  return requestJson<Theme[]>("/comparisons/themes", "Falha ao carregar temas");
}

export function fetchComparison(themeId: string): Promise<ComparisonData> {
  return requestJson<ComparisonData>(
    `/comparisons/${encodeURIComponent(themeId)}`,
    `Comparação para '${themeId}' não encontrada`
  );
}

export function fetchGameRound(size: number): Promise<GameRoundQuestion[]> {
  return requestJson<GameRoundQuestion[]>(
    `/game/round?n=${encodeURIComponent(size)}`,
    "Falha ao carregar questões do jogo"
  );
}

export function submitGameAnswer(questionId: string, guessedCandidate: string): Promise<GameAnswer> {
  return requestJson<GameAnswer>("/game/answer", "Falha ao conferir a resposta", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question_id: questionId, guessed_candidate: guessedCandidate }),
  });
}

export function fetchStats(): Promise<Stats> {
  return requestJson<Stats>("/stats", "Falha ao carregar estatísticas");
}
