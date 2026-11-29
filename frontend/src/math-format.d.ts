export type MathPiece = string | { latex: string; raw: string; display: boolean; start: number }
export function parseMath(text: string, block?: boolean): MathPiece[]
