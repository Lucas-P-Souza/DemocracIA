export type CandidateStatus = "registered" | "rejected" | "withdrawn";

export interface Candidate {
  slug: string;
  name: string;
  ballot_name: string | null;
  party: string;
  party_acronym: string;
  number: number | null;
  pdf_filename: string;
  source_url: string | null;
  status: CandidateStatus;
  status_note: string | null;
  aliases: string[];
}

export interface Citation {
  chunk_id: string;
  literal_excerpt: string;
  source_index: number;
}

export interface Statement {
  candidate: string;
  candidate_name: string;
  party: string;
  status_note: string | null;
  text: string;
  citations: Citation[];
}

export interface SourcePayload {
  chunk_id: string;
  candidate: string;
  page: number;
  section: string;
  text: string;
}

export type DiscardReason =
  | "unverified_citation"
  | "unsupported_number"
  | "unsupported_statement"
  | "topic_drift"
  | "cross_attribution"
  | "duplicate"
  | "statement_form"
  | "past_action";

export interface ChatResponse {
  original_question: string;
  rewritten_question: string;
  abstain: boolean;
  abstain_reason: string | null;
  verified_statements: Statement[];
  discarded_statements_count: number;
  discard_reasons: Partial<Record<DiscardReason, number>>;
  skipped_candidates: string[];
  notice: string | null;
  sources: SourcePayload[];
}

export interface ChatHistoryEntry {
  role: "user" | "assistant";
  content: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  isError?: boolean;
  rewritten_question?: string;
  abstain?: boolean;
  abstain_reason?: string | null;
  verified_statements?: Statement[];
  discarded_statements_count?: number;
  discard_reasons?: Partial<Record<DiscardReason, number>>;
  notice?: string | null;
  sources?: SourcePayload[];
}

export interface Theme {
  id: string;
  name: string;
  description: string;
  keywords: string[];
}

export interface ComparisonStatement {
  text: string;
  citations?: { chunk_id: string; literal_excerpt: string }[];
}

export interface CandidateComparison {
  candidate_name: string;
  party: string;
  covered: boolean;
  status?: string;
  status_message?: string | null;
  statements: ComparisonStatement[];
  sources: {
    chunk_id: string;
    page: number;
    end_page?: number;
    section: string;
    text: string;
  }[];
}

export interface ComparisonData {
  theme: string;
  theme_name: string;
  description: string;
  generated_at: string;
  model: string;
  prompt_version: string;
  candidates: Record<string, CandidateComparison>;
  missing_candidates?: string[];
}

export interface GameRoundQuestion {
  id: string;
  masked_text: string;
  theme: string;
  options: string[];
}

export interface GameAnswer {
  correct: boolean;
  correct_candidate: {
    slug: string;
    name: string;
    party: string;
    status_note: string | null;
  };
  original_text: string;
  page: number | null;
  section: string;
}

export interface Stats {
  candidates: number;
  indexed_chunks: number;
  comparison_themes: number;
  game_questions: number;
  chat_model: string;
  comparator_model: string;
  embed_model: string;
  rerank_model: string;
}
