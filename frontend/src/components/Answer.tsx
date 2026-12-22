import clsx from 'clsx'
import Markdown, { defaultUrlTransform } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { citationFromHref, CITE_PREFIX, linkCitations } from '../lib/citations'
import { articleName } from '../lib/format'

interface Props {
  text: string
  streaming: boolean
  /** Labels the tools actually returned; null while the answer is still streaming. */
  verified: Set<string> | null
  onOpen: (label: string) => void
}

const keepCitations = (url: string) => (url.startsWith(CITE_PREFIX) ? url : defaultUrlTransform(url))

export function Answer({ text, streaming, verified, onOpen }: Props) {
  return (
    <div className={clsx('prose-answer font-serif text-[17px] text-ink', streaming && 'caret')}>
      <Markdown
        remarkPlugins={[remarkGfm]}
        urlTransform={keepCitations}
        components={{
          a({ href, children }) {
            const label = citationFromHref(href)
            if (label == null) {
              return (
                <a href={href} target="_blank" rel="noreferrer" className="text-navy underline underline-offset-2">
                  {children}
                </a>
              )
            }
            if (verified != null && !verified.has(label)) {
              return (
                <s
                  className="font-sans text-[0.82em] text-warn"
                  title="El modelo citó este artículo sin haberlo consultado. La cita se descarta."
                >
                  {articleName(label)}
                </s>
              )
            }
            return (
              <button
                type="button"
                onClick={() => onOpen(label)}
                className={clsx(
                  'cite cursor-pointer font-sans text-[0.82em] font-medium whitespace-nowrap text-ink',
                  verified == null && 'opacity-70',
                )}
                title="Abrir el texto del artículo"
              >
                {articleName(label)}
              </button>
            )
          },
        }}
      >
        {linkCitations(text)}
      </Markdown>
    </div>
  )
}
