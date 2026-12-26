/** Small formatting helpers shared by page components. */

/** Fraction -> two-decimal percentage string, e.g. 0.1837 -> "18.37". */
export const pct2 = (x: number): string => (100 * x).toFixed(2);

/** Fraction -> one-decimal percentage string, e.g. 0.1595 -> "15.9" (approx.). */
export const pct1 = (x: number): string => (100 * x).toFixed(1);

/** Fixed-decimal number. */
export const fixed = (x: number, digits = 2): string => x.toFixed(digits);
