import React, { useMemo } from 'react';
import katex from 'katex';

export interface KatexInlineProps {
  math: string;
  display?: boolean;
  className?: string;
}

export const KatexMath: React.FC<KatexInlineProps> = ({ math, display = false, className = '' }) => {
  const html = useMemo(
    () =>
      katex.renderToString(math, {
        throwOnError: false,
        displayMode: display,
      }),
    [math, display]
  );

  return (
    <span
      className={className}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};
