const CITATION = /\[([A-Z][A-Z0-9_]*-\d+[A-Z]?)\]/g
export const CITE_PREFIX = '#cite/'

/**
 * Turn "[CST-64]" markers into markdown links that the answer renderer shows as citation
 * marks. Markers inside code spans are left alone.
 */
export function linkCitations(markdown: string): string {
  return markdown
    .split(/(`[^`]*`)/)
    .map((part, i) =>
      i % 2 === 1
        ? part
        : part.replace(CITATION, (_, label: string) => `[${label}](${CITE_PREFIX}${label})`),
    )
    .join('')
}

export function citationFromHref(href: string | undefined): string | null {
  return href?.startsWith(CITE_PREFIX) ? href.slice(CITE_PREFIX.length) : null
}
