import React from "react";
import { Info } from "lucide-react";

export const DISCLAIMER_TEXT =
  "Ferramenta independente e educacional. Não recomenda voto. As respostas são geradas por IA a partir dos planos de governo protocolados no TSE e podem conter erros — confira sempre a fonte citada.";

export const Disclaimer: React.FC = () => (
  <div
    role="note"
    className="border-b border-amber-200 dark:border-amber-900/60 bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200"
  >
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-1.5 sm:py-2 flex items-start gap-2 text-[11px] sm:text-xs leading-snug">
      <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
      <p>{DISCLAIMER_TEXT}</p>
    </div>
  </div>
);
