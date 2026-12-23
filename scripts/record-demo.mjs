// Records the README demo against the live site and checks that the answers are real.
//   node scripts/record-demo.mjs https://laboral.example.com out/
// Writes numbered JPEG frames to out/frames/ (ffmpeg turns them into a GIF) and
// out/answers.json with each answer and its verified citations. Exits non-zero when an
// answer was not written by Gemini, has no verified citation or reports an error.
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { chromium } from 'playwright'

const [base, out = 'demo-out'] = process.argv.slice(2)
if (!base) throw new Error('usage: record-demo.mjs <base-url> [out-dir]')

const QUESTIONS = [
  'Me despidieron sin justa causa tras 3 años con contrato indefinido y salario de $3.500.000. ¿Cuánto es la indemnización?',
  '¿Cuántos días de vacaciones me corresponden por año trabajado?',
]
const FRAME_MS = 400

const framesDir = join(out, 'frames')
await mkdir(framesDir, { recursive: true })

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1, locale: 'es-CO' })

let frame = 0
const snap = async () => {
  const file = join(framesDir, `${String(frame++).padStart(5, '0')}.jpg`)
  await page.screenshot({ path: file, type: 'jpeg', quality: 85 })
}
const hold = async (ms) => {
  for (let t = 0; t < ms; t += FRAME_MS) {
    await snap()
    await page.waitForTimeout(FRAME_MS)
  }
}

// Server-sent events from /api/chat, parsed once each stream ends.
const streams = []
page.on('response', async (res) => {
  if (!res.url().endsWith('/api/chat')) return
  const body = await res.text().catch(() => '')
  const events = body
    .split('\n\n')
    .map((block) => {
      const type = /^event: (.+)$/m.exec(block)?.[1]
      const data = /^data: (.+)$/m.exec(block)?.[1]
      return type ? { type, data: data ? JSON.parse(data) : null } : null
    })
    .filter(Boolean)
  streams.push({ status: res.status(), events })
})

const ask = async (question, typed) => {
  const before = streams.length
  if (typed) {
    await page.locator('#question').click()
    for (const ch of question) {
      await page.keyboard.type(ch)
      if (ch === ' ') await snap()
    }
    await hold(600)
    await page.keyboard.press('Enter')
  } else {
    await page.getByRole('button', { name: question }).click()
  }
  // Streaming: the form shows "Detener" until the answer is complete.
  await page
    .getByRole('button', { name: 'Detener' })
    .waitFor({ timeout: 15_000 })
    .catch(() => {}) // a very fast answer may finish before the button is seen
  const deadline = Date.now() + 240_000
  while (await page.getByRole('button', { name: 'Detener' }).isVisible()) {
    if (Date.now() > deadline) {
      console.error(`no answer within 4 minutes: ${question}`)
      await page.getByRole('button', { name: 'Detener' }).click()
      break
    }
    await snap()
    await page.waitForTimeout(FRAME_MS)
  }
  while (streams.length === before) await page.waitForTimeout(100)
  await hold(2400)
  return streams.at(-1)
}

await page.goto(base, { waitUntil: 'networkidle' })
await hold(2000)

const answers = []
for (const [i, question] of QUESTIONS.entries()) {
  if (i > 0) {
    await page.getByRole('button', { name: 'Nueva conversación' }).click()
    await hold(800)
  }
  const stream = await ask(question, i > 0)
  const types = stream.events.map((e) => e.type)
  const citations = stream.events.find((e) => e.type === 'citations')?.data ?? null
  const errors = stream.events.filter((e) => e.type === 'error').map((e) => e.data)
  const done = stream.events.find((e) => e.type === 'done')?.data ?? null
  const text = stream.events.filter((e) => e.type === 'token').map((e) => e.data.text).join('')
  answers.push({
    question,
    trace_id: stream.events.find((e) => e.type === 'meta')?.data.trace_id ?? null,
    status: stream.status,
    done,
    cited: (citations?.sources ?? []).map((c) => c.id),
    invalid_citations: citations?.invalid ?? null,
    errors,
    events: [...new Set(types)],
    answer: text,
  })

  if (i === 0) {
    // Open the first verified citation to show the article text beside the answer.
    const cite = page.locator('button.cite').first()
    if (await cite.count()) {
      await cite.scrollIntoViewIfNeeded()
      await cite.click()
      await hold(3200)
    }
  }
}

await browser.close()

// The traces show each step's tool calls and timing, which explains a slow or failed answer.
// The API lists traces only by id, so read the ones these answers returned.
const traceIds = answers.map((a) => a.trace_id).filter(Boolean)
const traces = await Promise.all(
  traceIds.map((id) => fetch(new URL(`/api/traces/${id}`, base)).then((r) => r.json())),
).catch((err) => [{ error: String(err) }])
await writeFile(join(out, 'answers.json'), JSON.stringify({ answers, traces }, null, 2))
console.log(JSON.stringify(answers, null, 2))
console.log('traces:')
for (const t of traces) {
  const { steps, answer, ...summary } = t
  console.log(JSON.stringify(summary))
  for (const step of steps ?? []) console.log('  ', JSON.stringify(step).slice(0, 400))
}

const bad = answers.filter(
  (a) => a.status !== 200 || a.errors.length > 0 || a.cited.length === 0 || a.done?.provider !== 'gemini',
)
if (bad.length) {
  console.error(`answers without verified citations or with errors: ${bad.map((a) => a.question).join(' | ')}`)
  process.exit(1)
}
