import React from "react";

interface StatusTagProps {
  note: string | null | undefined;
  className?: string;
}

export const StatusTag: React.FC<StatusTagProps> = ({ note, className = "" }) => {
  if (!note) return null;
  return (
    <span
      title={note}
      className={`inline-block text-[10px] font-medium leading-tight px-1.5 py-0.5 rounded border border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-300 ${className}`}
    >
      {note}
    </span>
  );
};
