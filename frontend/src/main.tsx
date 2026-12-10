import { VisuallyHidden } from '@astryxdesign/core/VisuallyHidden'
import '@astryxdesign/core/astryx.css'
import '@fontsource-variable/inter'
import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/jetbrains-mono'
import { useEffect, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, HashRouter, Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { Activity, ArrowDownToLine, ArrowLeft, ArrowRight, AudioWaveform, BookOpen, CircuitBoard,
  Database, FlaskConical, Gauge, Layers3, Menu, PanelTop, Pause, Play, ScanLine, ShieldCheck,
  Thermometer, TriangleAlert } from 'lucide-react'
import { LineChart, PlateChart, Spectrogram } from './charts'
import type { Acquisition, Benchmark, Diagnosis, Frame, Index, Trace } from './types'
import './style.css'

const routes = [
  ['/dashboard', 'Mission Control', ScanLine],
  ['/twin', 'Digital Twin', Layers3],
  ['/signals', 'Signal Laboratory', AudioWaveform],
  ['/physics', 'Physics Laboratory', FlaskConical],
  ['/diagnostics', 'Damage Diagnostics', ShieldCheck],
  ['/simulation', 'Robustness Laboratory', Gauge],
  ['/models', 'Model Benchmark', Activity],
  ['/datasets', 'Dataset Explorer', Database],
  ['/research', 'Research Center', BookOpen],
  ['/reports', 'Reports', ArrowDownToLine],
] as const

const portable = './replay/'
const percent = (value: number | null | undefined) => value == null ? '—' : (100 * value).toFixed(1) + '%'
const decimal = (value: number | null | undefined, digits = 3) => value == null ? '—' : value.toFixed(digits)
const time = (stamp: string) => stamp.replace(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})$/, '$1-$2-$3 $4:$5:$6')
const tone = (state: string) => state === 'No damage detected' ? 'ok' : state === 'Damage indicated' ? 'alert' : 'warn'

async function get<T>(url: string, signal?: AbortSignal, body?: unknown): Promise<T> {
  const options = body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}
  const response = await fetch(url, { ...options, signal })
  if (!response.ok) throw new Error('Request failed (' + response.status + ')')
  return response.json() as Promise<T>
}

function Card({ title, detail, children, className = '' }: {
  title: string; detail?: ReactNode; children: ReactNode; className?: string
}) {
  return <section className={'card ' + className}>
    <div className="card-head"><h2>{title}</h2>{detail && <span>{detail}</span>}</div>
    {children}
  </section>
}

function Reading({ label, value, detail, color = '' }: {
  label: string; value: string; detail: string; color?: string
}) {
  return <div className="reading"><span>{label}</span><strong className={color}>{value}</strong><small>{detail}</small></div>
}

function DiagnosisCard({ result }: { result: Diagnosis }) {
  return <Card title="Reliability assessment" detail={<ShieldCheck size={16} />}>
    <div className="card-body">
      <div className={'decision ' + tone(result.status)}><span className="dot" />{result.status}</div>
      <p>{result.reason}.</p>
      <dl className="details">
        <div><dt>Damage probability</dt><dd>{percent(result.damage_probability)}</dd></div>
        <div><dt>Binary prediction set</dt><dd>{result.prediction_set.join(' · ') || 'Empty'}</dd></div>
        <div><dt>Ensemble disagreement</dt><dd>{percent(result.disagreement)}</dd></div>
        <div><dt>Most probable class</dt><dd>{result.predicted_label ?? '—'}</dd></div>
      </dl>
    </div>
  </Card>
}

function MapCard({ result, index }: { result: Diagnosis; index: Index }) {
  const [paths, setPaths] = useState(true)
  const [truth, setTruth] = useState(false)
  const [method, setMethod] = useState(result.coordinate_map ? 'coordinates' : 'continuous')
  const alternatives = { known: result.known_site_map, coordinates: result.coordinate_map }
  const map = (method === 'known' || method === 'coordinates' ? alternatives[method] : undefined) ?? result.map
  return <Card title="Damage intensity map" detail={<span className="mono">500 × 500 mm</span>} className="plate-card">
    <div className="map-options">
      {result.known_site_map && <select aria-label="Localization method" value={method} onChange={e => setMethod(e.target.value)}>
        <option value="continuous">Continuous RAPID</option><option value="known">Known sites</option>
        {result.coordinate_map && <option value="coordinates">Coordinate regression</option>}
      </select>}
      <label><input type="checkbox" checked={paths} onChange={e => setPaths(e.target.checked)} /> Contributing paths</label>
      <label><input type="checkbox" checked={truth} onChange={e => setTruth(e.target.checked)} /> Reference position</label>
    </div>
    <PlateChart diagnosis={{ ...result, map }} sensors={index.sensors} paths={paths} truth={truth} />
    <div className="map-legend"><span>0</span><i /><span>1</span><span>Relative intensity</span></div>
    <div className="card-foot">
      <span>● Transducer</span><span>┄ Contributing path</span><span className="warn">□ Reference disc</span>
    </div>
  </Card>
}

function Signals({ trace, pathPicker, full = false }: { trace?: Trace; pathPicker: ReactNode; full?: boolean }) {
  const [view, setView] = useState<'filtered' | 'raw' | 'residual' | 'envelope'>('filtered')
  const [fixed, setFixed] = useState(false)
  return <>
    <Card title="Pitch-catch waveform" detail={pathPicker}>
      {!trace ? <p className="card-body">Loading waveform…</p> : <>
        <div className="chart-tabs" role="group" aria-label="Waveform view">
          {(['filtered', 'raw', 'residual', 'envelope'] as const).map(item =>
            <button key={item} aria-pressed={view === item} onClick={() => setView(item)}>{item}</button>)}
          {view === 'filtered' && full && <label><input type="checkbox" checked={fixed}
            onChange={e => setFixed(e.target.checked)} /> Fixed reference</label>}
        </div>
        <LineChart height={full ? 284 : 189} x={trace.time_us} xlabel="Time (µs)" ylabel="Amplitude (V)"
          lines={view === 'filtered' ? [{ values: fixed ? trace.fixed_reference : trace.reference, color: '#e9ac6c' }, { values: trace.filtered }]
            : [{ values: trace[view] }]} />
        {view === 'filtered' && <div className="card-foot"><span className="accent">━ Measured, bandpassed</span>
          <span className="warn">━ {fixed ? 'Fixed healthy reference' : 'Temperature-conditioned healthy reference'}</span></div>}
      </>}
    </Card>
    {full && trace && <div className="columns">
      <Card title="Frequency spectrum"><LineChart x={trace.frequency_khz} lines={[{ values: trace.spectrum }]} xlabel="Frequency (kHz)" ylabel="Amplitude (V)" /></Card>
      <Card title="Short-time Fourier transform" detail="Frequency (kHz)">
        <Spectrogram z={trace.stft.magnitude} maxTime={trace.stft.time_us.at(-1)!} maxFrequency={trace.stft.frequency_khz.at(-1)!} />
      </Card>
    </div>}
  </>
}

function Physics() {
  const [velocity, setVelocity] = useState(2500)
  const distances = Array.from({ length: 25 }, (_, i) => i * 25)
  return <div className="columns">
    <Card title="Travel-time model" detail="t = d / v">
      <div className="card-body"><label>Assumed group velocity <strong className="mono">{velocity} m/s</strong>
        <input type="range" min="600" max="6500" step="50" value={velocity} onChange={e => setVelocity(+e.target.value)} /></label></div>
      <LineChart x={distances} lines={[{ values: distances.map(d => d * 1000 / velocity) }]} xlabel="Path length (mm)" ylabel="Travel time (µs)" />
    </Card>
    <Card title="Physics-guided features"><div className="card-body prose">
      <p>The feature model estimates a broad arrival window for each transducer pair using the plate geometry and apparent group velocities of 600–6,500 m/s.</p>
      <p>Two features measure residual energy inside that window. Temperature regression estimates a healthy waveform for each path.</p>
      <p>The illustrative travel-time calculation uses one velocity. The measured plate supports multiple dispersive modes.</p>
    </div></Card>
  </div>
}

function BenchmarkTable({ benchmark }: { benchmark: Benchmark }) {
  const [selection, setModel] = useState('')
  const model = benchmark.models[selection] ? selection : benchmark.primary_model ?? 'AeroTwin'
  const entry = benchmark.models[model]
  return <>
    <Card title="Cooling-arm model comparison" detail="Higher AUROC is better">
      <div className="table-scroll"><table>
        <thead><tr><th>Model</th><th>AUROC</th><th>AUPRC</th><th>Macro-F1</th><th>False negative</th><th>False positive</th><th>ECE</th></tr></thead>
        <tbody>{Object.entries(benchmark.models).map(([name, value]) =>
          <tr key={name} className={name === model ? 'row-selected' : ''}>
            <th><button onClick={() => setModel(name)}>{name}</button></th>
            <td>{decimal(value.auroc)}</td><td>{decimal(value.auprc)}</td><td>{decimal(value.macro_f1)}</td>
            <td>{percent(value.fnr)}</td><td>{percent(value.fpr)}</td><td>{decimal(value.ece)}</td>
          </tr>)}</tbody>
      </table></div>
    </Card>
    <div className="columns">
      <Card title={model + ' risk and coverage'} detail={'Coverage ' + percent(entry.conformal_coverage)}>
        <LineChart x={entry.risk_coverage.map(point => point.coverage)} lines={[{ values: entry.risk_coverage.map(point => point.risk) }]} xlabel="Accepted fraction by confidence rank" ylabel="Error rate" />
      </Card>
      <Card title="Confusion matrix" detail="Rows are measured labels"><div className="table-scroll"><table>
        <thead><tr><th>Label</th>{benchmark.labels.map(label => <th key={label}>{label}</th>)}</tr></thead>
        <tbody>{entry.confusion_matrix.map((row, i) => <tr key={benchmark.labels[i]}><th>{benchmark.labels[i]}</th>
          {row.map((n, j) => <td key={j}>{n}</td>)}</tr>)}</tbody>
      </table></div></Card>
    </div>
  </>
}

function V2Results({ benchmark }: { benchmark: Benchmark }) {
  const [split, setSplit] = useState('expanded_cooling')
  const localization = benchmark.localization_comparison?.[split]
  const matrix = benchmark.condition_matrix
  if (!localization || !matrix) return null
  const calibration = benchmark.calibration
  const splitNames: Record<string, string> = {
    expanded_cooling: 'Expanded cooling set', published_v1_cooling: 'Published V1 cooling set',
    new_cooling: 'New cooling acquisitions',
  }
  return <>
    <Card title="Localization and prediction-set coverage" detail={<select aria-label="Benchmark split" value={split} onChange={e => setSplit(e.target.value)}>
      {Object.entries(splitNames).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
    </select>}>
      <div className="table-scroll"><table>
        <thead><tr><th>Spatial method</th><th>Mean error</th><th>Within 50 mm</th><th>Localizations</th></tr></thead>
        <tbody>{Object.entries(localization).map(([name, m]) => <tr key={name}><th>{name}</th>
          <td>{decimal(m.mean_mm, 1)} mm</td><td>{percent(m.fraction_within_50_mm)}</td><td>{m.localized} / {m.n}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="card-body"><p>The known-site model chooses among four fixed positions. Coordinate regression estimates a point on the plate. Continuous RAPID searches spatial path evidence.</p></div>
      <div className="table-scroll"><table>
        <thead><tr><th>Detector</th><th>Set coverage</th><th>Mean set size</th><th>Acceptance</th><th>Selective error</th></tr></thead>
        <tbody>{Object.entries(matrix[split]).map(([name, m]) => <tr key={name}><th>{name}</th>
          <td>{percent(m.conformal_coverage)} ({m.covered} / {m.n})</td><td>{decimal(m.mean_set_size, 2)}</td>
          <td>{percent(m.acceptance)}</td><td>{percent(m.selective_error)}</td>
        </tr>)}</tbody>
      </table></div>
      {calibration && <div className="card-body"><p>Nominal V2 coverage {percent(calibration.nominal_coverage)}. Calibration used {calibration.counts.healthy} healthy and {calibration.counts.damage} damaged {calibration.source}.</p></div>}
    </Card>
  </>
}

function Research() {
  return <div className="columns">
    <Card title="Experimental protocol"><div className="prose card-body">
      <p>Open Guided Waves #2 provides ultrasonic pitch-catch measurements on a 500 × 500 × 2 mm CFRP plate with 12 transducers. Four reversible discs indicate reference positions.</p>
      <p>The 40 kHz pilot trains on warming observations, reserves warming acquisitions for binary conformal calibration, and tests on the first cooling arm. A separate evaluation holds out temperatures above 52 °C and a second healthy cycle.</p>
      <p>Each reference damage position has one thermal cycle on one plate. Within-cycle estimates can share experimental history. Nominal conformal coverage assumes exchangeability.</p>
    </div></Card>
    <Card title="References"><div className="prose card-body">
      <p>Moll et al. (2019), Temperature affected guided wave propagation in a composite plate. <a href="https://doi.org/10.1038/s41597-019-0208-1">Read the paper <ArrowRight size={13} /></a></p>
      <p>Open Guided Waves #2 measured records, CC0. <a href="https://doi.org/10.6084/m9.figshare.c.4488089.v1">Open dataset <ArrowRight size={13} /></a></p>
      <p>Angelopoulos and Bates (2021), split conformal prediction. <a href="https://arxiv.org/abs/2107.07511">Read the paper <ArrowRight size={13} /></a></p>
      <p><a href="https://github.com/Saswat545/AeroTwin/blob/main/research/v2_results.md">V2 results and limitations <ArrowRight size={13} /></a></p>
    </div></Card>
  </div>
}

function download(name: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data, null, 2) + '\n'], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = name
  anchor.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 500)
}

function Workstation() {
  const { pathname } = useLocation()
  const [menu, setMenu] = useState(false)
  const [index, setIndex] = useState<Index>()
  const [benchmark, setBenchmark] = useState<Benchmark>()
  const [available, setAvailable] = useState<Acquisition[]>([])
  const [api, setApi] = useState(false)
  const [id, setId] = useState('')
  const [frame, setFrame] = useState<Frame>()
  const [trace, setTrace] = useState<Trace>()
  const [path, setPath] = useState('1,7')
  const [playing, setPlaying] = useState(false)
  const [events, setEvents] = useState<Diagnosis[]>([])
  const [error, setError] = useState('')
  const [scenario, setScenario] = useState('Original')
  const [test, setTest] = useState<Diagnosis>()
  const [missing, setMissing] = useState<number[]>([])
  const [snr, setSnr] = useState('')
  const [label, setLabel] = useState('All')
  const [comparison, setComparison] = useState('Logistic fixed')

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([get<Index>(portable + 'index.json', controller.signal),
      get<Benchmark>(portable + 'benchmark.json', controller.signal)])
      .then(async ([data, metrics]) => {
        setIndex(data); setBenchmark(metrics); setAvailable(data.measurements)
        setComparison(data.models[0])
        setId(data.measurements.find(m => m.label === 'D12')?.id ?? data.measurements[0].id)
        if (location.hostname.endsWith('.github.io')) return
        try {
          const health = await get<{ ready: boolean }>('/api/v1/health', controller.signal)
          if (!health.ready) return
          const activeBenchmark = await get<Benchmark>('/api/v1/benchmarks', controller.signal)
          if (activeBenchmark.primary_model !== metrics.primary_model) return
          const acquisitions = await get<Acquisition[]>('/api/v1/measurements?limit=1000', controller.signal)
          setApi(true); setAvailable(acquisitions)
        } catch {
          // The portable replay is available without a local model service.
        }
      }).catch(err => { if (!controller.signal.aborted) setError(String(err)) })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!id || !index) return
    const controller = new AbortController()
    setFrame(undefined); setTrace(undefined); setTest(undefined); setError('')
    const bundled = index.measurements.some(record => record.id === id)
    const request = bundled ? get<Frame>(portable + id + '.json', controller.signal)
      : get<Diagnosis>('/api/v1/predict', controller.signal, { id, include_maps: true })
        .then(diagnosis => ({ diagnosis, scenarios: {}, traces: [], models: {} }))
    request.then(data => {
      setFrame(data)
      setEvents(previous => [data.diagnosis, ...previous.filter(event => event.id !== id)].slice(0, 12))
      if (data.traces.length && !api) setPath(p => data.traces.some(t => p === t.actuator + ',' + t.receiver)
        ? p : data.traces[0].actuator + ',' + data.traces[0].receiver)
    }).catch(err => { if (!controller.signal.aborted) setError(String(err)) })
    return () => controller.abort()
  }, [id, index, api])

  useEffect(() => {
    if (!frame || frame.diagnosis.id !== id) return
    const [actuator, receiver] = path.split(',').map(Number)
    const bundled = frame.traces.find(t => t.actuator === actuator && t.receiver === receiver)
    if (bundled) { setTrace(bundled); return }
    if (!api) return
    const controller = new AbortController()
    setTrace(undefined)
    get<Trace>('/api/v1/signals/process', controller.signal, { id, actuator, receiver })
      .then(setTrace).catch(err => { if (!controller.signal.aborted) setError(String(err)) })
    return () => controller.abort()
  }, [frame, path, api, id])

  useEffect(() => {
    if (!playing || !index) return
    if (api) {
      const start = Math.max(0, available.findIndex(entry => entry.id === id))
      const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
      const socket = new WebSocket(protocol + '//' + location.host + '/ws/replay?start=' + start)
      socket.onmessage = event => setId((JSON.parse(event.data) as Diagnosis).id)
      socket.onclose = () => setPlaying(false)
      return () => { socket.onclose = null; socket.close() }
    }
    const timer = window.setInterval(() => {
      const list = index.measurements
      setId(current => list[(list.findIndex(entry => entry.id === current) + 1) % list.length].id)
    }, 1800)
    return () => window.clearInterval(timer)
    // The selected acquisition is captured only when playback starts.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, index, api, available])

  useEffect(() => { setMenu(false) }, [pathname])

  const result = frame?.diagnosis
  const display = test ?? frame?.scenarios[scenario] ?? result
  const current = available.findIndex(item => item.id === id)
  const options = api ? Array.from({ length: 12 }, (_, i) => i + 1)
    .flatMap(a => Array.from({ length: 12 - a }, (_, i) => ({ actuator: a, receiver: a + i + 1 })))
    : frame?.traces ?? []
  const pathPicker = <select aria-label="Sensor path" value={path} onChange={e => setPath(e.target.value)}>
    {options.map(t => <option value={t.actuator + ',' + t.receiver} key={t.actuator + ',' + t.receiver}>T{t.actuator} → T{t.receiver}</option>)}
  </select>
  const show = (acquisition: Acquisition) => { setPlaying(false); setId(acquisition.id) }
  const step = (direction: number) => show(available[(current + direction + available.length) % available.length])
  const page = routes.find(([route]) => route === pathname)?.[1] ?? 'AeroTwin'
  const header = <div className="page-head">
    <div><div className="kicker"><span /> OPEN GUIDED WAVES / CFRP PLATE</div><h1>{page}</h1>
      <p>{pathname === '/dashboard' ? 'Composite panel condition from recorded ultrasonic measurements.' : index?.dataset}</p></div>
    <div className="page-actions">
      <label>Acquisition<select aria-label="Acquisition" value={id} onChange={e => show(available.find(r => r.id === e.target.value)!)}>
        {available.map(r => <option value={r.id} key={r.id}>{r.label} · {r.temperature_c.toFixed(1)} °C · {time(r.timestamp)}</option>)}
      </select></label>
    </div>
  </div>
  const stats = result && <div className="readings">
    <Reading label="Panel condition" value={result.status} detail={index?.primary_model ?? 'AeroTwin ensemble'} color={tone(result.status)} />
    <Reading label="Surface temperature" value={result.temperature_c.toFixed(1) + ' °C'} detail="Mean of two surface probes" />
    <Reading label="Active transducers" value={result.active_sensors.length + ' / 12'} detail={result.active_paths + ' recorded paths'} />
    <Reading label="Excitation frequency" value={result.frequency_hz / 1000 + ' kHz'} detail="Five-cycle Hann tone burst" />
  </div>
  const replayBar = result && <div className="replay">
    <div className="replay-buttons">
      <button title="Previous acquisition" aria-label="Previous acquisition" onClick={() => step(-1)}><ArrowLeft size={15} /></button>
      <button className="replay-play" onClick={() => setPlaying(p => !p)}>{playing ? <Pause size={15} /> : <Play size={15} />}{playing ? 'Pause' : 'Play replay'}</button>
      <button title="Next acquisition" aria-label="Next acquisition" onClick={() => step(1)}><ArrowRight size={15} /></button>
    </div>
    <div className="replay-position"><strong className="mono">{time(result.timestamp)}</strong><span>Acquisition {current + 1} of {available.length}</span></div>
  </div>
  const history = <Card title="Recent replay observations" detail={events.length}>
    <div className="event-list">{events.map(event => <div className="event" key={event.id}>
      <span className={'dot ' + tone(event.status)} /><span>{event.status}<small>{event.label} · {time(event.timestamp)}</small></span>
      <span className="mono">{event.temperature_c.toFixed(1)} °C</span>
    </div>)}</div>
  </Card>

  async function simulate() {
    setError('')
    try {
      setTest(await get<Diagnosis>('/api/v1/simulate', undefined, {
        id, snr_db: snr === '' ? null : Number(snr), missing, seed: 42,
      }))
    } catch (err) { setError(String(err)) }
  }

  return <div className="shell">
    <aside className={'sidebar ' + (menu ? 'open' : '')}>
      <Link to="/" className="brand"><img width="40" height="40" alt="" src={import.meta.env.BASE_URL + "mark.svg"} /><span>AeroTwin<small>RESEARCH WORKSTATION</small></span></Link>
      <div className="nav-group">WORKSPACE</div>
      <nav aria-label="Workspace">{routes.map(([url, title, Icon]) => <NavLink to={url} key={url}><Icon size={17} /><span>{title}</span></NavLink>)}</nav>
      <div className="sidebar-foot"><div className="mono"><span className="dot ok" />RECORDED DATA</div><a href="https://github.com/Saswat545/AeroTwin">Source repository <ArrowRight size={12} /></a></div>
    </aside>
    <main>
      <div className="topbar">
        <button className="mobile-menu" aria-label="Toggle navigation" aria-expanded={menu} onClick={() => setMenu(m => !m)}><Menu size={20} /></button>
        <span><PanelTop size={15} /> AeroTwin <b>/</b> {page}</span>
        <span className="dataset-pill"><span className="dot" />{api ? 'Local model service' : 'Portable experimental replay'}</span>
      </div>
      <div className="content">
      {pathname !== '/' && header}
      {error && <div role="alert" className="error"><TriangleAlert size={16} />{error}</div>}
      <Routes>
        <Route path="/" element={<>
          <div className="hero">
            <div className="hero-copy">
              <h1>Locating damage with guided waves</h1>
              <p>Follow an ultrasonic pulse across a carbon-fibre plate. Compare its measured response with a healthy reference and inspect where AeroTwin places the damage.</p>
              <div className="hero-actions"><Link className="primary" to="/dashboard">Open Mission Control <ArrowRight size={17} /></Link><Link to="/research">Read the methods <ArrowRight size={15} /></Link></div>
            </div>
            {result && index && <div className="hero-plate"><PlateChart diagnosis={result} sensors={index.sensors} paths={true} truth={false} /><div className="mono">RECORDED ACQUISITION · {result.frequency_hz / 1000} kHz</div></div>}
          </div>
          <section className="findings"><h2>Cooling-arm results</h2><div className="finding-grid">
          <div><strong>20.6 mm</strong><p>Mean position error across 37 damaged acquisitions at four trained sites.</p></div>
          <div><strong>46 / 46<VisuallyHidden> covered outcomes on the cooling holdout</VisuallyHidden></strong><p>Prediction sets containing the measured label. The model accepted 27 decisions.</p></div>
          <div><strong>121–357 mm</strong><p>Mean error when a site was excluded from training, depending on the site.</p></div>
          </div><Link to="/models">Explore the benchmark <ArrowRight size={15}/></Link></section>
        </>} />
        <Route path="/dashboard" element={result && index ? <>{stats}{replayBar}
          <div className="main-grid"><MapCard result={result} index={index} /><div className="stack">
            <DiagnosisCard result={result} /><Signals trace={trace} pathPicker={pathPicker} />
          </div></div>{history}</> : <p>Loading measured acquisition…</p>} />
        <Route path="/twin" element={result && index && <>{replayBar}<div className="main-grid">
          <MapCard result={result} index={index} /><div className="stack"><Card title="Digital twin state"><div className="card-body">
            <dl className="details"><div><dt>Acquisition</dt><dd>{time(result.timestamp)}</dd></div>
              <div><dt>Reference condition</dt><dd>{result.label}</dd></div>
              <div><dt>Thermal cycle</dt><dd>{result.acquisition_run}</dd></div>
              <div><dt>Active transducers</dt><dd>{result.active_sensors.length} / 12</dd></div></dl>
          </div></Card>{history}</div>
        </div><Card title="Replay temperature history" detail={<Thermometer size={16} />}>
          <LineChart x={available.map((_, i) => i + 1)} lines={[{ values: available.map(r => r.temperature_c) }]} xlabel="Acquisition index" ylabel="Surface °C" />
        </Card></>} />
        <Route path="/signals" element={<Signals trace={trace} pathPicker={pathPicker} full />} />
        <Route path="/physics" element={<Physics />} />
        <Route path="/diagnostics" element={result && index && <div className="main-grid"><MapCard result={result} index={index} />
          <div className="stack"><DiagnosisCard result={result} /><Card title="Spatial estimate"><div className="card-body">
            <dl className="details"><div><dt>Continuous intensity peak</dt><dd>{result.map?.peak_mm?.join(', ') ?? '—'} mm</dd></div>
              {result.known_site_map && <div><dt>Known-site estimate</dt><dd>{result.known_site_map.peak_mm?.join(', ') ?? '—'} mm</dd></div>}
              {result.coordinate_map && <div><dt>Regressed coordinates</dt><dd>{result.coordinate_map.peak_mm?.map(value => value.toFixed(1)).join(', ') ?? '—'} mm</dd></div>}
              <div><dt>Sensor removal sensitivity</dt><dd>{decimal(result.map?.sensor_jackknife_mm, 1)} mm</dd></div>
              <div><dt>Reference disc</dt><dd>{result.damage_mm?.join(', ') ?? 'None'}{result.damage_mm && ' mm'}</dd></div></dl>
            <p>Median peak movement after removing one sensor at a time.</p>
          </div></Card><Card title="Compare model output" detail={<select aria-label="Comparison model" value={comparison} onChange={e => setComparison(e.target.value)}>
            {index.models.map(name => <option key={name}>{name}</option>)}</select>}>
            <div className="card-body">{frame?.models[comparison] ? <>
              <p>{frame.models[comparison].status} · {percent(frame.models[comparison].damage_probability)} damage probability</p>
            </> : api ? <button onClick={async () => {
              try {
                const response = await get<Diagnosis>('/api/v1/predict', undefined, { id, model: comparison })
                setFrame(current => current?.diagnosis.id === id ? { ...current, models: { ...current.models, [comparison]: response } } : current)
              } catch (err) { setError(String(err)) }
            }}>Run comparison</button> : <p>Choose a bundled acquisition to compare models.</p>}</div>
          </Card></div></div>} />
        <Route path="/simulation" element={display && index && <>
          <Card title="Perturbation controls"><div className="card-body controls">
            <label>Recorded-signal scenario<select value={scenario} onChange={e => { setScenario(e.target.value); setTest(undefined) }}>
              {['Original', ...Object.keys(frame?.scenarios ?? {})].map(name => <option key={name}>{name}</option>)}
            </select></label>
            {api && <><label>SNR in dB<input type="number" min="0" max="60" value={snr} onChange={e => setSnr(e.target.value)} placeholder="Original" /></label>
              <label>Disabled sensors<select multiple value={missing.map(String)} onChange={e => setMissing(Array.from(e.target.selectedOptions, o => Number(o.value)))}>
                {Object.keys(index.sensors).map(n => <option value={n} key={n}>T{n}</option>)}</select></label>
              <button className="primary" onClick={simulate}>Run simulation</button></>}
          </div></Card>
          <div className="main-grid"><MapCard result={display} index={index} /><DiagnosisCard result={display} /></div>
          {benchmark && <Card title="Robustness benchmark" detail="Held-out cooling acquisitions">
            <div className="table-scroll"><table><thead><tr><th>Condition</th><th>AUROC</th><th>Acceptance</th><th>Set coverage</th></tr></thead>
              <tbody>{Object.entries(benchmark.robustness).map(([name, metrics]) => <tr key={name}><th>{name}</th>
                <td>{decimal(metrics.auroc)}</td><td>{percent(metrics.acceptance)}</td><td>{percent(metrics.conformal_coverage)}</td></tr>)}</tbody>
            </table></div>
          </Card>}
        </>} />
        <Route path="/models" element={benchmark && <><V2Results benchmark={benchmark} /><BenchmarkTable benchmark={benchmark} />
          {benchmark.neural_baselines && <Card title="CPU convolutional baselines"><div className="table-scroll"><table>
            <thead><tr><th>Model</th><th>AUROC</th><th>Macro-F1</th><th>Set coverage</th><th>Acceptance</th></tr></thead>
            <tbody>{Object.entries(benchmark.neural_baselines).map(([name, metrics]) => <tr key={name}>
              <th>{name}</th><td>{decimal(metrics.auroc)}</td><td>{decimal(metrics.macro_f1)}</td>
              <td>{percent(metrics.conformal_coverage)}</td><td>{percent(metrics.acceptance)}</td>
            </tr>)}</tbody>
          </table></div></Card>}
          <div className="columns">
          <Card title="Environmental holdouts"><div className="card-body"><dl className="details">
            <div><dt>Hot holdout AUROC</dt><dd>{decimal(benchmark.temperature_shift?.auroc)}</dd></div>
            <div><dt>Hot holdout acceptance</dt><dd>{percent(benchmark.temperature_shift?.acceptance)}</dd></div>
            <div><dt>Second healthy cycle false positive rate</dt><dd>{percent(benchmark.independent_healthy_cycle?.fpr)}</dd></div>
          </dl></div></Card>
          <Card title="Unseen reference positions"><div className="table-scroll"><table><thead><tr><th>Held out</th><th>Binary AUROC</th><th>RAPID error</th>{benchmark.primary_model && <th>Coordinate error</th>}</tr></thead>
            <tbody>{benchmark.unseen_positions.map(m => <tr key={m.held_out}><th>{m.held_out}</th><td>{decimal(m.auroc)}</td><td>{decimal(m.localization_mean_mm, 1)} mm</td>
              {benchmark.primary_model && <td>{decimal(m.coordinate_regression_mean_mm, 1)} mm</td>}</tr>)}</tbody>
          </table></div></Card>
        </div></>} />
        <Route path="/datasets" element={index && benchmark && <Card title="Measured acquisitions" detail={<select aria-label="Filter by condition" value={label} onChange={e => setLabel(e.target.value)}>
          {['All', ...benchmark.labels].map(name => <option key={name}>{name}</option>)}</select>}>
          <div className="table-scroll"><table><thead><tr><th>Timestamp</th><th>Condition</th><th>Surface °C</th><th>Paths</th><th>Partition</th><th>Replay</th></tr></thead>
            <tbody>{Object.entries(benchmark.partitions).flatMap(([part, records]) => records.filter(r => label === 'All' || r.label === label).map(r =>
              <tr key={r.id}><th>{time(r.timestamp)}</th><td>{r.label}</td><td>{r.temperature_c.toFixed(2)}</td><td>{r.path_count}</td>
                <td>{part.replaceAll('_', ' ')}</td><td>{available.some(m => m.id === r.id) && <Link to="/dashboard" onClick={() => show(r)}>Open <ArrowRight size={13} /></Link>}</td></tr>))}</tbody>
          </table></div></Card>} />
        <Route path="/research" element={<Research />} />
        <Route path="/reports" element={<div className="columns"><Card title="Diagnostic report"><div className="card-body prose">
          <p>Export this acquisition’s source metadata, reliability assessment, model outputs and spatial intensity.</p>
          <button className="primary" disabled={!result} onClick={() => download('aerotwin-' + id + '.json', { ...result, source: index?.dataset, models: frame?.models })}><ArrowDownToLine size={16} />Export diagnosis</button>
        </div></Card><Card title="Benchmark report"><div className="card-body prose">
          <p>Export experimental partitions, scores, sensitivity tests and CPU measurements.</p>
          <button className="primary" disabled={!benchmark} onClick={() => download('aerotwin-benchmark.json', benchmark)}><ArrowDownToLine size={16} />Export benchmark</button>
        </div></Card></div>} />
        <Route path="*" element={<p>This workspace page is unavailable. <Link to="/dashboard">Open Mission Control</Link></p>} />
      </Routes>
      <footer><span>AeroTwin · Experimental composite panel replay</span><Link to="/research">Methods and data provenance <ArrowRight size={12} /></Link></footer>
      </div>
    </main>
  </div>
}

const Router = location.hostname.endsWith('.github.io') ? HashRouter : BrowserRouter
createRoot(document.getElementById('root')!).render(<Router><Workstation /></Router>)
