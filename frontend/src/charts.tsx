import { useEffect, useRef } from 'react'
import type { Diagnosis, Index } from './types'

const ink = '#8ea5bb'
const cyan = '#22d3ee'

function useCanvas(draw: (ctx: CanvasRenderingContext2D, width: number, height: number) => void) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const paint = () => {
      const { width, height } = canvas.getBoundingClientRect()
      const ratio = window.devicePixelRatio || 1
      canvas.width = width * ratio
      canvas.height = height * ratio
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      draw(ctx, width, height)
    }
    const observer = new ResizeObserver(paint)
    observer.observe(canvas)
    paint()
    return () => observer.disconnect()
  }, [draw])
  return ref
}

function color(value: number, map: boolean) {
  const stops = map ? [[17, 30, 54], [30, 72, 121], [22, 170, 182], [222, 244, 140]]
    : [[14, 26, 47], [28, 66, 122], [61, 160, 202], [254, 215, 117]]
  const position = Math.max(0, Math.min(1, value)) * (stops.length - 1)
  const i = Math.min(Math.floor(position), stops.length - 2)
  return stops[i].map((v, j) => Math.round(v + (stops[i + 1][j] - v) * (position - i)))
}

function raster(ctx: CanvasRenderingContext2D, z: number[][], left: number, top: number, width: number,
                height: number, map: boolean) {
  const buffer = document.createElement('canvas')
  buffer.width = z[0].length
  buffer.height = z.length
  const bufferContext = buffer.getContext('2d')!
  const image = bufferContext.createImageData(buffer.width, buffer.height)
  const max = map ? 1 : Math.max(1e-12, ...z.map(row => Math.max(...row)))
  z.forEach((row, j) => row.forEach((value, i) => {
    image.data.set([...color(value / max, map), 255], 4 * ((z.length - j - 1) * row.length + i))
  }))
  bufferContext.putImageData(image, 0, 0)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(buffer, left, top, width, height)
}

export function PlateChart({ diagnosis, sensors, paths, truth }: {
  diagnosis: Diagnosis
  sensors: Index['sensors']
  paths: boolean
  truth: boolean
}) {
  const ref = useCanvas((ctx, w, h) => {
    const size = Math.min(w - 66, h - 54)
    const left = (w - size) / 2 + 12
    const top = 16
    const x = (mm: number) => left + mm * size / 500
    const y = (mm: number) => top + size - mm * size / 500
    const plate = diagnosis.map
    if (plate?.intensity.length) raster(ctx, plate.intensity, left, top, size, size, true)
    ctx.font = '10px "JetBrains Mono Variable", monospace'
    ctx.lineWidth = 1
    for (let p = 0; p <= 500; p += 100) {
      ctx.strokeStyle = '#e2f3ff28'
      ctx.beginPath()
      ctx.moveTo(x(p), y(0)); ctx.lineTo(x(p), y(500))
      ctx.moveTo(x(0), y(p)); ctx.lineTo(x(500), y(p)); ctx.stroke()
      ctx.fillStyle = ink
      ctx.textAlign = 'center'
      ctx.fillText(String(p), x(p), y(0) + 15)
      ctx.textAlign = 'right'
      ctx.fillText(String(p), left - 9, y(p) + 4)
    }
    if (paths) {
      ctx.strokeStyle = '#e2f8ff8c'
      ctx.setLineDash([3, 4])
      for (const path of plate?.paths ?? []) {
        const a = sensors[path.actuator], b = sensors[path.receiver]
        ctx.beginPath(); ctx.moveTo(x(a[0]), y(a[1])); ctx.lineTo(x(b[0]), y(b[1])); ctx.stroke()
      }
      ctx.setLineDash([])
    }
    Object.entries(sensors).forEach(([id, [a, b]]) => {
      const active = diagnosis.active_sensors.includes(Number(id))
      ctx.fillStyle = active ? '#e5f9fc' : '#6c7184'
      ctx.strokeStyle = '#0a213a'
      ctx.beginPath(); ctx.arc(x(a), y(b), 3.6, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
      ctx.textAlign = 'center'
      ctx.fillText('T' + id, x(a), y(b) + (b > 250 ? 14 : -8))
    })
    if (plate?.peak_mm && diagnosis.status !== 'No damage detected') {
      const [a, b] = plate.peak_mm
      ctx.strokeStyle = '#f7fddf'
      ctx.lineWidth = 1.5
      ctx.beginPath(); ctx.arc(x(a), y(b), 7, 0, Math.PI * 2)
      ctx.moveTo(x(a) - 10, y(b)); ctx.lineTo(x(a) + 10, y(b))
      ctx.moveTo(x(a), y(b) - 10); ctx.lineTo(x(a), y(b) + 10); ctx.stroke()
    }
    if (truth && diagnosis.damage_mm) {
      const [a, b] = diagnosis.damage_mm
      ctx.strokeStyle = '#ffb759'
      ctx.strokeRect(x(a) - 5, y(b) - 5, 10, 10)
    }
    ctx.fillStyle = ink
    ctx.textAlign = 'center'
    ctx.fillText('X (mm)', left + size / 2, y(0) + 32)
    ctx.save(); ctx.translate(left - 44, top + size / 2); ctx.rotate(-Math.PI / 2)
    ctx.fillText('Y (mm)', 0, 0); ctx.restore()
  })
  return <canvas ref={ref} className="plate-canvas" role="img" aria-label="Damage intensity and twelve transducer locations on the 500 mm composite plate" />
}

export function LineChart({ x, lines, xlabel, ylabel, height = 220 }: {
  x: number[]
  lines: { values: number[]; color?: string }[]
  xlabel: string
  ylabel: string
  height?: number
}) {
  const ref = useCanvas((ctx, w, h) => {
    const left = 65, top = 14, right = w - 34, bottom = h - 44
    const minX = x[0], maxX = x.at(-1) ?? 1
    const minY = Math.min(0, ...lines.map(line => Math.min(...line.values)))
    const maxY = Math.max(minY + 1e-9, ...lines.map(line => Math.max(...line.values)))
    const toX = (value: number) => left + (value - minX) / Math.max(maxX - minX, 1e-9) * (right - left)
    const toY = (value: number) => bottom - (value - minY) / (maxY - minY) * (bottom - top)
    ctx.font = '10px "JetBrains Mono Variable", monospace'
    ctx.fillStyle = ink
    ctx.strokeStyle = '#263b51'
    for (let i = 0; i <= 4; i++) {
      const xt = left + (right - left) * i / 4, yt = top + (bottom - top) * i / 4
      ctx.beginPath(); ctx.moveTo(xt, top); ctx.lineTo(xt, bottom)
      ctx.moveTo(left, yt); ctx.lineTo(right, yt); ctx.stroke()
      ctx.textAlign = 'center'
      ctx.fillText((minX + (maxX - minX) * i / 4).toLocaleString(undefined, { maximumFractionDigits: 1 }), xt, bottom + 16)
      ctx.textAlign = 'right'
      const tick = maxY - (maxY - minY) * i / 4
      ctx.fillText(w > 380 ? Number(tick.toPrecision(3)).toString() : tick.toPrecision(2), left - 7, yt + 3)
    }
    for (const line of lines) {
      ctx.strokeStyle = line.color ?? cyan
      ctx.lineWidth = 1.15
      ctx.beginPath()
      line.values.forEach((value, i) => {
        if (i === 0) ctx.moveTo(toX(x[i]), toY(value))
        else ctx.lineTo(toX(x[i]), toY(value))
      })
      ctx.stroke()
    }
    ctx.fillStyle = ink
    ctx.textAlign = 'center'
    ctx.fillText(xlabel, (left + right) / 2, h - 7)
    ctx.save(); ctx.translate(11, (top + bottom) / 2); ctx.rotate(-Math.PI / 2)
    ctx.fillText(ylabel, 0, 0); ctx.restore()
  })
  return <canvas ref={ref} style={{ height }} className="chart-canvas" role="img" aria-label={ylabel + ' by ' + xlabel} />
}

export function Spectrogram({ z, maxTime, maxFrequency }: { z: number[][]; maxTime: number; maxFrequency: number }) {
  const ref = useCanvas((ctx, w, h) => {
    const left = 44, top = 10, width = w - 61, height = h - 47
    raster(ctx, z, left, top, width, height, false)
    ctx.fillStyle = ink
    ctx.font = '10px "JetBrains Mono Variable", monospace'
    for (let i = 0; i <= 4; i++) {
      ctx.textAlign = 'center'; ctx.fillText(String(Math.round(i * maxTime / 4)), left + i * width / 4, h - 22)
      ctx.textAlign = 'right'; ctx.fillText(String(Math.round(i * maxFrequency / 4)), left - 7, top + height * (1 - i / 4) + 4)
    }
    ctx.textAlign = 'center'; ctx.fillText('Time (µs)', w / 2, h - 6)
  })
  return <canvas ref={ref} className="chart-canvas" style={{ height: 205 }} role="img" aria-label="Short-time Fourier transform magnitude, frequency in kilohertz by time" />
}
