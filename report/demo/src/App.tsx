import { useEffect, useReducer, useState } from 'react'
import { Button } from '@/components/ui/button'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import data from './batches.json'
import { initial, metrics, policies, reduce, speeds, type Batch, type Policy, type Speed } from './state'

const batches = data.batches as Batch[]
const speedNames = ['短用時', '中用時', '長用時']
const policyNames: Record<Policy, string> = { baseline: '預測得分最接近 0.5', rating: '分差總和最小', minimax: '最懸殊的一局最小', cap0: '沒有人分差變大' }
const policyKeys = ['Q', 'W', 'E', 'R']
const scopeOf = (speed: Speed) => data.scope.find(s => s.speed === speed)!
const fixed = (v: number, d = 3) => v.toFixed(d)

function Pawn({ black = false }: { black?: boolean }) {
  return <svg viewBox="-40 -100 80 104" className="pawn" aria-hidden="true">
    <path d="M-12,-68a12,12 0 1 0 24,0a12,12 0 1 0 -24,0zM-16,-56h32v7h-32zM-9,-49C-9,-36 -14,-24 -21,-13h42C14,-24 9,-36 9,-49zM-25,-13h50v13h-50z" fill={black ? 'currentColor' : 'var(--paper)'} stroke="currentColor" strokeWidth="2.5"/>
  </svg>
}

// 原配與重配並列；改善為綠、變差為紅、相同為墨色，沿用海報「誤差變大為紅」的意思。
// 換對手數只是重配的幅度，沒有好壞，不上色。
function Compare({ label, before, after, show, digits = 0, neutral = false }: { label: string; before: number; after: number; show: boolean; digits?: number; neutral?: boolean }) {
  const tone = neutral || !show || Math.abs(after - before) < 1e-9 ? '' : after < before ? 'better' : 'worse'
  return <tr><th>{label}</th><td>{fixed(before, digits)}</td><td className={tone}>{show ? fixed(after, digits) : '—'}</td></tr>
}

export default function App() {
  const [state, dispatch] = useReducer((s: ReturnType<typeof initial>, a: Parameters<typeof reduce>[1]) => reduce(s, a, batches), null, () => initial(batches, Math.random()))
  const [pending, setPending] = useState<Speed | null>(null)
  const { speed, policy, current, step, viewed } = state
  const batch = current === null ? null : batches[current]
  const send = (action: Parameters<typeof reduce>[1]) => { setPending(null); dispatch(action) }
  // 換用時會清除合計；已有合計時要求再按一次。
  const chooseSpeed = (v: Speed) => {
    if (v === speed) { setPending(null); return }
    if (viewed.length && pending !== v) { setPending(v); return }
    send({ type: 'speed', speed: v, random: Math.random() })
  }
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.repeat || event.altKey || event.ctrlKey || event.metaKey) return
      const key = event.key.toLowerCase()
      if (['shift', 'control', 'alt', 'meta', 'capslock'].includes(key)) return
      if (['1', '2', '3'].includes(key)) { chooseSpeed(speeds[Number(key) - 1]); return }
      // 焦點在按鈕上時，瀏覽器會把空白鍵也當成點擊；攔下預設動作，一次按鍵只前進一步。
      if (key === ' ') { event.preventDefault(); send({ type: 'next', random: Math.random() }); return }
      if (key === 'backspace') { event.preventDefault(); send({ type: 'back' }); return }
      const p = policyKeys.indexOf(key.toUpperCase())
      if (p >= 0) { send({ type: 'policy', policy: policies[p] }); return }
      if (pending) setPending(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const scope = scopeOf(speed)
  const remaining = batches.filter((b, i) => b.speed === speed && !state.seen.includes(i)).length
  const total = batches.filter(b => b.speed === speed).length
  const before = batch && metrics(batch, batch.pairs.observed)
  const after = batch && metrics(batch, batch.pairs[policy])
  const totals = viewed.map(i => [metrics(batches[i], batches[i].pairs.observed), metrics(batches[i], batches[i].pairs[policy])])
  const games = totals.reduce((s, [o]) => s + o.games, 0)
  const pooled = (f: (m: ReturnType<typeof metrics>) => number, k: 0 | 1) => totals.reduce((s, t) => s + f(t[k]), 0)
  const order = batch ? [...batch.white.keys()].sort((a, b) => batch.white[b].rating - batch.white[a].rating) : []

  return <main data-step={step}>
    <header>
      <h1>棋逢對手，<em>誰佔上風？</em></h1>
      <div className="controls">
        <div className="control">
          <span className="control-label">用時</span>
          <ToggleGroup type="single" value={speed} onValueChange={v => v && chooseSpeed(v as Speed)} aria-label="用時">
            {speeds.map((v, i) => <ToggleGroupItem key={v} value={v} data-pending={pending === v || undefined}>{v}<span className="speed-cn">{speedNames[i]}</span><kbd>{i + 1}</kbd></ToggleGroupItem>)}
          </ToggleGroup>
        </div>
      </div>
    </header>
    <p className="status-line" role="status">
      {pending
        ? <span className="confirm">再按一次 {speeds.indexOf(pending) + 1}（或再點 {pending}）換到{speedNames[speeds.indexOf(pending)]}，會清除已看 {viewed.length} 批的合計；按其他鍵取消。</span>
        : 'arena 開賽時，同一批入場的玩家同時配對。固定每人的執棋顏色，只換對手，比較原本的配對與重新配對。'}
    </p>

    <div className="control policy-control">
      <span className="control-label">重配的目標</span>
      <ToggleGroup type="single" value={policy} onValueChange={v => v && send({ type: 'policy', policy: v as Policy })} aria-label="重配的目標">
        {policies.map((p, i) => <ToggleGroupItem key={p} value={p}>{policyNames[p]}{p === 'baseline' && <span className="mine">我的算法</span>}<kbd>{policyKeys[i]}</kbd></ToggleGroupItem>)}
      </ToggleGroup>
    </div>

    <div className="workspace">
      <section className="round" aria-label="本批展示">
        <div className="round-head">
          <ol className="steps" aria-label="展示進度">
            {['原本的配對', '重新配對', '歷史上的實際勝率'].map((text, i) => <li key={text} aria-current={step === i ? 'step' : undefined}>{i + 1} {text}</li>)}
          </ol>
          <span className="drawn">{batch ? `這批 ${batch.white.length} 局 · ` : ''}已抽 {total - remaining} / {total} 批</span>
        </div>
        {!batch ? <div className="empty exhausted">
          <h2>這個用時的批次已看完</h2>
          <p>換一個用時，或重開這個用時的展示。</p>
          <Button onClick={() => send({ type: 'reset', random: Math.random() })}>重開展示並清除合計</Button>
        </div> : <>
          <div className="pairs" role="table" aria-label="本批每一局的白方預測得分">
            <div className="pair-row axis" role="row">
              <span role="columnheader"><Pawn/>白方</span>
              <span role="columnheader"><Pawn black/>對手</span>
              <span role="columnheader" className="outcome-head">{step === 2 ? '歷史相近對局（白方）' : '模型預測'}</span>
              <span role="columnheader" className="track-head" lang="en">
                {[0, .25, .5, .75, 1].map(t => <i key={t} style={{ left: `${t * 100}%` }}>{String(t)}</i>)}
                <b>White expected score (draw = ½)</b>
              </span>
            </div>
            {order.map(i => {
              const o = batch.pairs.observed[i], j = batch.pairs[policy][i]
              const so = batch.score[i][o], sn = batch.score[i][j]
              const shown = step > 0 ? sn : so
              const moved = step > 0 && j !== o
              // 第三步才查歷史：對重配後的這一對，找條件相近的真實對局。
              const hist = batch.hist[i][j], histN = batch.histN[i][j], win = batch.histWin[i][j], draw = batch.histDraw[i][j]
              return <div key={`${current}-${i}`} className="pair-row" role="row">
                <span role="cell" className="who"><b>{batch.white[i].rating}</b><small>RD {batch.white[i].rd}</small></span>
                <span role="cell" className="who">
                  {moved ? <><s>{batch.black[o].rating}</s><span aria-hidden="true">→</span><b>{batch.black[j].rating}</b></> : <b>{batch.black[o].rating}</b>}
                  <small>RD {batch.black[step > 0 ? j : o].rd}</small>
                </span>
                <span role="cell" className="outcome">
                  {step === 2 && hist !== null && win !== null && draw !== null
                    ? <><b>勝 {Math.round(win * 100)}%</b><span>和 {Math.round(draw * 100)}% · {histN.toLocaleString()} 局</span></>
                    : <b className="model">{fixed(shown, 2)}</b>}
                </span>
                <span role="cell" className="track" aria-label={`原本 ${fixed(so, 2)}${step > 0 ? `，重配後 ${fixed(sn, 2)}` : ''}${step === 2 && hist !== null ? `；歷史相近對局 ${fixed(hist, 2)}` : ''}`}>
                  <span className="band"/>
                  {moved && <span className="span" style={{ left: `${Math.min(so, sn) * 100}%`, width: `${Math.abs(sn - so) * 100}%` }}/>}
                  {moved && <span className="dot ghost" style={{ left: `${so * 100}%` }}/>}
                  {step === 2 && hist !== null && <span className="hist" style={{ left: `${hist * 100}%` }} title={`歷史相近對局的白方平均得分 ${fixed(hist, 2)}（${histN.toLocaleString()} 局）`}/>}
                  <span className={`dot ${shown < .25 || shown > .75 ? 'out' : ''}`} style={{ left: `${shown * 100}%` }}/>
                </span>
              </div>
            })}
          </div>
          <p className="legend"><span><i className="key-dot"/>模型預測</span>{step === 2 && <span><i className="key-hist"/>歷史相近對局的實際平均得分</span>}<span><i className="key-band"/>0.25–0.75</span></p>
          <p className="note">{step === 2
            ? '歷史相近對局：一至九月同用時、分差與平均評分落在同一分位數組、高 RD 與否相同的真實對局。勝率是白方勝的比例；棕色記號是白方平均得分（和局記半分）。這些是條件相近的其他對局，不是這一局的賽果。'
            : '紅點是模型認為一方明顯佔上風。評分取整到 10 分。'}</p>
          <div className="advance">
            <Button onClick={() => send({ type: 'next', random: Math.random() })}>{[`用「${policyNames[policy]}」重配`, '查歷史上相近對局的實際勝率', '抽下一批'][step]}<kbd>Space</kbd></Button>
            {step > 0 && <Button variant="outline" onClick={() => send({ type: 'back' })}>上一步<kbd>Backspace</kbd></Button>}
          </div>
        </>}
      </section>

      <aside className="summary">
        <h2>這一批的變化</h2>
        {before && after && <table>
          <thead><tr><th/><th>原配</th><th>重配</th></tr></thead>
          <tbody>
            <Compare label="平均 |預測得分 − 0.5|" before={before.imbalance} after={after.imbalance} show={step > 0} digits={3}/>
            <Compare label="懸殊局（底色外）" before={before.lopsided} after={after.lopsided} show={step > 0}/>
            <Compare label="批內最大分差" before={before.maxGap} after={after.maxGap} show={step > 0}/>
            <Compare label="分差變大的玩家" before={before.worse} after={after.worse} show={step > 0}/>
            <Compare label="換了對手的局" before={before.changed} after={after.changed} show={step > 0} neutral/>
            {step === 2 && <Compare label="歷史相近 |得分 − 0.5|" before={before.history} after={after.history} show digits={3}/>}
          </tbody>
        </table>}
        <h3>已看 {viewed.length} 批，共 {games} 局</h3>
        {totals.length ? <table className="pooled">
          <thead><tr><th/><th>原配</th><th>重配</th></tr></thead>
          <tbody>
            <Compare label="平均 |預測得分 − 0.5|" before={pooled(m => m.imbalance * m.games, 0) / games} after={pooled(m => m.imbalance * m.games, 1) / games} show digits={3}/>
            <Compare label="歷史相近 |得分 − 0.5|" before={pooled(m => m.history * m.counted, 0) / pooled(m => m.counted, 0)} after={pooled(m => m.history * m.counted, 1) / pooled(m => m.counted, 1)} show digits={3}/>
            <Compare label="懸殊局" before={pooled(m => m.lopsided, 0)} after={pooled(m => m.lopsided, 1)} show/>
            <Compare label="分差變大的玩家局" before={0} after={pooled(m => m.worse, 1)} show/>
          </tbody>
        </table> : <p className="note">按空白鍵重配後，這一批計入合計。</p>}
        <div className="caveats">
          <h3>怎麼解讀</h3>
          <ul>
            <li><b>沒有實際賽果</b>：重配的對局沒有下過。歷史相近對局是條件相近的其他人的平均結果，不經過模型，用來檢查模型的判斷；換一種較粗的分組，方向相同。</li>
            <li><b>我的算法用同一個模型最佳化又評分</b>，模型那一列必然較接近 0.5；歷史相近與分差各列才是交叉檢查。</li>
            <li><b>只展示 4 到 12 局的開賽批</b>：只占{speedNames[speeds.indexOf(speed)]}開賽批的 {scope.eligible.toLocaleString()} / {scope.batches.toLocaleString()} 批；多數開賽批只有一到三局，幾乎沒有替換空間。</li>
            <li><b>RD 大會讓預測靠近 0.5</b>，不代表實力接近。</li>
          </ul>
        </div>
      </aside>
    </div>

    <footer>
      <p><b>2014 年 10–12 月 arena 開賽批</b> · 每種用時至多抽 40 批 · 基準模型（評分與 RD）以一至九月估計 · 開賽批沒有本場前局，近況修正不起作用 · 固定執棋顏色，只換對手 · 預測得分 = 勝的機率 + ½ × 和的機率</p>
      <p>快捷鍵：空白鍵前進 · Backspace 看原本的配對 · 1 / 2 / 3 切換用時（有合計時按兩次）· Q / W / E / R 切換重配目標</p>
    </footer>
  </main>
}
