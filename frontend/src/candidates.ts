import { Candidate } from "./types";

export function displayName(candidate: Candidate): string {
  return candidate.ballot_name || candidate.name;
}

const collator = new Intl.Collator("pt-BR", { sensitivity: "base" });

export function sortByBallotName(candidates: Candidate[]): Candidate[] {
  return [...candidates].sort((a, b) => collator.compare(displayName(a), displayName(b)));
}

export function shuffle<T>(items: readonly T[]): T[] {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}
