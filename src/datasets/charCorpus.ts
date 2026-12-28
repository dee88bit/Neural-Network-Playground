import type { DatasetSample } from '../engine/types';

export const RHYME_TEXT =
  'twinkle twinkle little star how i wonder what you are up above the world so high like a diamond in the sky ';

export interface CharCorpus {
  text: string;
  vocab: string[];
  charToIdx: Map<string, number>;
  idxToChar: string[];
  samples: DatasetSample[];
  seqLen: number;
}

export function formatCharToken(ch: string): string {
  return ch === ' ' ? '␣' : ch;
}

export function buildCharCorpus(seqLen = 8, text = RHYME_TEXT): CharCorpus {
  const vocab = Array.from(new Set(text.split(''))).sort();
  const charToIdx = new Map<string, number>();
  vocab.forEach((ch, idx) => charToIdx.set(ch, idx));

  const oneHot = (ch: string): number[] => {
    const vec = new Array<number>(vocab.length).fill(0);
    const idx = charToIdx.get(ch) ?? 0;
    vec[idx] = 1;
    return vec;
  };

  const samples: DatasetSample[] = [];
  for (let i = 0; i + seqLen < text.length; i++) {
    const seqInputs: number[][] = [];
    const seqTargets: number[][] = [];
    const tokens: string[] = [];
    const targetTokens: string[] = [];
    for (let t = 0; t < seqLen; t++) {
      const chIn = text[i + t];
      const chOut = text[i + t + 1];
      seqInputs.push(oneHot(chIn));
      seqTargets.push(oneHot(chOut));
      tokens.push(formatCharToken(chIn));
      targetTokens.push(formatCharToken(chOut));
    }
    samples.push({
      seqInputs,
      seqTargets,
      tokens,
      targetTokens,
      label: charToIdx.get(text[i + seqLen]) ?? 0,
    });
  }

  return {
    text,
    vocab,
    charToIdx,
    idxToChar: vocab,
    samples,
    seqLen,
  };
}
