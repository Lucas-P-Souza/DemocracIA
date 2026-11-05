import {
  Candidate,
  ChatResponse,
  ComparisonData,
  GameQuestion,
  Theme,
} from "./types";

const API_BASE = "/api";

export async function fetchCandidates(): Promise<Candidate[]> {
  const res = await fetch(`${API_BASE}/candidates`);
  if (!res.ok) throw new Error("Falha ao carregar candidatos");
  return res.json();
}

export async function sendChatMessage(
  question: string,
  candidates: string[] | null,
  history: { role: string; content: string }[]
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, candidates, history }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Erro ao consultar o assistente");
  }
  return res.json();
}

export async function fetchThemes(): Promise<Theme[]> {
  const res = await fetch(`${API_BASE}/comparisons/themes`);
  if (!res.ok) throw new Error("Falha ao carregar temas");
  return res.json();
}

export async function fetchComparison(themeId: string): Promise<ComparisonData> {
  const res = await fetch(`${API_BASE}/comparisons/${themeId}`);
  if (!res.ok) throw new Error(`Comparação para '${themeId}' não encontrada`);
  return res.json();
}

export async function fetchGameQuestions(): Promise<GameQuestion[]> {
  const res = await fetch(`${API_BASE}/game/questions`);
  if (!res.ok) throw new Error("Falha ao carregar questões do jogo");
  return res.json();
}
