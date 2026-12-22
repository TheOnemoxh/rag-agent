export interface SseEvent {
  event: string
  data: string
}

/**
 * Incremental parser for a text/event-stream body. Feed it decoded chunks as they arrive;
 * it returns every event completed so far and keeps the unfinished tail for the next call.
 */
export function createSseParser() {
  let buffer = ''
  return (chunk: string): SseEvent[] => {
    buffer += chunk.replace(/\r\n?/g, '\n')
    const events: SseEvent[] = []
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      let event = 'message'
      const data: string[] = []
      for (const line of block.split('\n')) {
        if (line.startsWith(':')) continue
        const colon = line.indexOf(':')
        const field = colon === -1 ? line : line.slice(0, colon)
        const value = colon === -1 ? '' : line.slice(colon + 1).replace(/^ /, '')
        if (field === 'event') event = value
        else if (field === 'data') data.push(value)
      }
      if (data.length) events.push({ event, data: data.join('\n') })
      boundary = buffer.indexOf('\n\n')
    }
    return events
  }
}
