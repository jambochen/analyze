import { describe, it, expect } from 'vitest'
import data from './batches.json'
import { initial, reduce, metrics, speeds, policies, type Batch } from './state'
const batches = data.batches as Batch[]
const perm = (p: number[]) => [...p].sort((a, b) => a - b).every((v, i) => v === i)
describe('展示資料契約', () => {
  it('只含匿名欄位、合法的一對一配法與 0 到 1 的預測得分', () => {
    for (const speed of speeds) expect(batches.filter(b => b.speed === speed).length).toBeGreaterThan(0)
    for (const b of batches) {
      expect(Object.keys(b).sort()).toEqual(['black', 'gap', 'hist', 'histDraw', 'histN', 'histWin', 'pairs', 'score', 'speed', 'white'])
      expect(b.hist.flat().every(v => v === null || (v >= 0 && v <= 1))).toBe(true)
      expect(b.histN.flat().every(v => Number.isInteger(v) && v >= 0)).toBe(true)
      const n = b.white.length
      expect(n).toBeGreaterThanOrEqual(4); expect(n).toBeLessThanOrEqual(12); expect(b.black).toHaveLength(n)
      for (const p of [...b.white, ...b.black]) { expect(Object.keys(p).sort()).toEqual(['rating', 'rd']); expect(p.rating % 10).toBe(0) }
      expect(b.score.flat().every(v => v >= 0 && v <= 1)).toBe(true)
      for (const k of ['observed', ...policies] as const) expect(perm(b.pairs[k])).toBe(true)
      expect(b.pairs.observed).toEqual([...Array(n).keys()])
    }
  })
  it('各配法不比原配差：最懸殊一局的偏離、總分差、最大分差、個人分差', () => {
    for (const b of batches) {
      const o = metrics(b, b.pairs.observed)
      const worst = (p: number[]) => Math.max(...p.map((j, i) => Math.abs(b.score[i][j] - .5)))
      expect(worst(b.pairs.baseline)).toBeLessThanOrEqual(worst(b.pairs.observed) + 1e-4)
      const sum = (p: number[]) => p.reduce((s, j, i) => s + b.gap[i][j], 0)
      expect(sum(b.pairs.rating)).toBeLessThanOrEqual(sum(b.pairs.observed))
      expect(metrics(b, b.pairs.minimax).maxGap).toBeLessThanOrEqual(o.maxGap)
      expect(metrics(b, b.pairs.cap0).worse).toBe(0)
      expect(o.worse).toBe(0); expect(o.changed).toBe(0)
    }
  })
})
describe('指標', () => {
  it('惡化以雙方各自的原對手比較', () => {
    const b: Batch = { speed: 'Blitz', white: [], black: [], score: [[.5, .9], [.2, .5]], gap: [[0, 300], [200, 100]], hist: [[.5, .8], [null, .5]], histN: [[10, 10], [0, 10]], histWin: [[.4, .7], [null, .4]], histDraw: [[.2, .2], [null, .2]], pairs: { observed: [0, 1], baseline: [1, 0], rating: [0, 1], minimax: [0, 1], cap0: [0, 1] } }
    const m = metrics(b, [1, 0])
    expect(m.imbalance).toBeCloseTo((.4 + .3) / 2)
    expect(m.lopsided).toBe(2)
    expect(m.maxGap).toBe(300)
    expect(m.worse).toBe(4)
    expect(m.changed).toBe(2)
    expect(m.history).toBeCloseTo(.3); expect(m.counted).toBe(1)
  })
})
describe('展示流程', () => {
  it('原配、重配、歷史三步；退回再前進不重複計入；下一批不重複', () => {
    let s = initial(batches, 0)
    expect(s.step).toBe(0)
    s = reduce(s, { type: 'next', random: 0 }, batches)
    s = reduce(s, { type: 'next', random: 0 }, batches)
    expect(s.step).toBe(2)
    s = reduce(reduce(s, { type: 'back' }, batches), { type: 'back' }, batches)
    expect(s.step).toBe(0)
    expect(reduce(s, { type: 'back' }, batches)).toBe(s)
    s = reduce(reduce(s, { type: 'next', random: 0 }, batches), { type: 'next', random: 0 }, batches)
    expect(s.viewed).toHaveLength(1)
    const previous = s.current
    s = reduce(s, { type: 'next', random: 0 }, batches)
    expect(s.current).not.toBe(previous); expect(s.step).toBe(0)
  })
  it('換目標保留合計；換用時重置', () => {
    let s = reduce(initial(batches, 0), { type: 'next', random: 0 }, batches)
    s = reduce(s, { type: 'policy', policy: 'cap0' }, batches)
    expect(s.viewed).toHaveLength(1); expect(s.step).toBe(1)
    s = reduce(s, { type: 'speed', speed: 'Classical', random: 0 }, batches)
    expect(s.viewed).toHaveLength(0); expect(batches[s.current!].speed).toBe('Classical')
  })
  it('抽完停住，可重開', () => {
    const tiny = [batches[0]]
    let s = initial(tiny, 0, tiny[0].speed)
    for (let i = 0; i < 5; i++) s = reduce(s, { type: 'next', random: 0 }, tiny)
    expect(s.current).toBe(null)
    s = reduce(s, { type: 'reset', random: 0 }, tiny)
    expect(s.current).toBe(0); expect(s.viewed).toHaveLength(0)
  })
})
