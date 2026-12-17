export const speeds = ['Bullet', 'Blitz', 'Classical'] as const
export type Speed = typeof speeds[number]
export const policies = ['baseline', 'rating', 'minimax', 'cap0'] as const
export type Policy = typeof policies[number]
export type Player = { rating: number; rd: number }
export type Batch = { speed: Speed; white: Player[]; black: Player[]; score: number[][]; gap: number[][]; hist: (number | null)[][]; histN: number[][]; histWin: (number | null)[][]; histDraw: (number | null)[][]; pairs: Record<'observed' | Policy, number[]> }
export type State = { speed: Speed; policy: Policy; current: number | null; step: 0 | 1 | 2; seen: number[]; viewed: number[] }
export type Action = { type: 'next'; random: number } | { type: 'back' } | { type: 'speed'; speed: Speed; random: number } | { type: 'policy'; policy: Policy } | { type: 'reset'; random: number }

// 一種配法在一批內的指標；分差的惡化分別以白、黑方各自的原對手比較。
export function metrics(batch: Batch, perm: number[]) {
  const n = perm.length, original = batch.pairs.observed
  let imbalance = 0, lopsided = 0, maxGap = 0, worse = 0, changed = 0, history = 0, counted = 0
  perm.forEach((j, i) => {
    const s = batch.score[i][j], g = batch.gap[i][j]
    imbalance += Math.abs(s - .5)
    const h = batch.hist[i][j]
    if (h !== null) { history += Math.abs(h - .5); counted++ }
    if (s < .25 || s > .75) lopsided++
    maxGap = Math.max(maxGap, g)
    if (g > batch.gap[i][original[i]]) worse++
    if (g > batch.gap[original.indexOf(j)][j]) worse++
    if (j !== original[i]) changed++
  })
  return { games: n, imbalance: imbalance / n, lopsided, maxGap, worse, changed, history: history / counted, counted }
}

export function draw(state: State, batches: Batch[], random: number): State {
  const seen = new Set(state.seen)
  const pool = batches.flatMap((b, i) => b.speed === state.speed && !seen.has(i) ? [i] : [])
  const current = pool.length ? pool[Math.floor(random * pool.length)] : null
  return { ...state, current, step: 0, seen: current === null ? state.seen : [...state.seen, current] }
}
export function initial(batches: Batch[], random: number, speed: Speed = 'Blitz', policy: Policy = 'baseline'): State {
  return draw({ speed, policy, current: null, step: 0, seen: [], viewed: [] }, batches, random)
}
export function reduce(state: State, action: Action, batches: Batch[]): State {
  if (action.type === 'speed') return action.speed === state.speed ? state : initial(batches, action.random, action.speed, state.policy)
  if (action.type === 'reset') return initial(batches, action.random, state.speed, state.policy)
  if (action.type === 'policy') return { ...state, policy: action.policy }
  if (state.current === null) return state
  if (action.type === 'back') return state.step > 0 ? { ...state, step: (state.step - 1) as 0 | 1 } : state
  if (state.step === 2) return draw(state, batches, action.random)
  if (state.step === 1) return { ...state, step: 2 }
  // 合計以批為單位記一次；退回再前進不重複計入。
  return { ...state, step: 1, viewed: state.viewed.includes(state.current) ? state.viewed : [...state.viewed, state.current] }
}
