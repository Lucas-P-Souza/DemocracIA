export interface Candidate {
  slug: str;
  name: str;
  ballot_name: string | null;
  party: string;
  party_acronym: string;
  number: number | null;
  pdf_filename: string;
  source_url: string | null;
  aliases: string[];
}

type str = string;

export interface Citation {
  chunk_id: string;
  literal_excerpt: string;
}

export interface Statement {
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

export interface ChatResponse {
  original_question: string;
  rewritten_question: string;
  abstain: boolean;
  abstain_reason: string | null;
  verified_statements: Statement[];
  discarded_statements_count: number;
  sources: SourcePayload[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  rewritten_question?: string;
  abstain?: boolean;
  abstain_reason?: string | null;
  verified_statements?: Statement[];
  discarded_statements_count?: number;
  sources?: SourcePayload[];
}

export interface Theme {
  id: string;
  name: string;
  description: string;
  keywords: string[];
}

export interface CandidateComparison {
  candidate_name: string;
  party: string;
  covered: boolean;
  status?: string;
  status_message?: string | null;
  statements: Statement[];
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
}

export interface GameQuestion {
  id: string;
  masked_text: string;
  correct_candidate: string;
  theme: string;
  source: {
    page: number;
    chunk_id: string;
    url: string | null;
  };
  approved: boolean;
}
