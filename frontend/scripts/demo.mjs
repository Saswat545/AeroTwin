import { chromium } from '@playwright/test'
import { mkdir } from 'node:fs/promises'
import { resolve } from 'node:path'

const output = resolve(process.argv[3] ?? '../artifacts/local/aerotwin-demo.webm')
const source = process.argv[2] ?? 'http://127.0.0.1:4173'
const browser = await chromium.launch()
const context = await browser.newContext({
  viewport: { width: 1440, height: 1060 },
  recordVideo: { dir: resolve('../artifacts/local/video'), size: { width: 1440, height: 1060 } },
})
const page = await context.newPage()
await mkdir(resolve(output, '..'), { recursive: true })

async function caption(message, duration = 3400) {
  await page.evaluate(text => {
    document.querySelector('#demo-caption')?.remove()
    const caption = document.createElement('div')
    caption.id = 'demo-caption'
    caption.textContent = text
    caption.style.cssText = 'position:fixed;z-index:100;bottom:22px;right:32px;max-width:730px;padding:15px 20px;color:#e8f8ff;background:#0b2033;border:1px solid #22d3ee;border-radius:8px;font:600 17px Inter,sans-serif;box-shadow:0 5px 30px #0008'
    document.body.append(caption)
  }, message)
  await page.waitForTimeout(duration)
}

try {
  await page.goto(source)
  await page.getByLabel('Damage intensity and twelve transducer locations on the 500 mm composite plate').waitFor()
  await caption('AeroTwin replays ultrasonic measurements from a composite plate with 12 transducers.')
  await page.getByRole('link', { name: 'Open Mission Control' }).click()
  await page.getByRole('heading', { name: 'Damage intensity map' }).waitFor()
  await page.getByText('Reference position', { exact: true }).click()
  await caption('The crosshair marks the coordinate regression estimate. The orange square marks the measured disc position.')
  await page.getByRole('link', { name: 'Signal Laboratory' }).click()
  await page.getByRole('heading', { name: 'Short-time Fourier transform' }).waitFor()
  await caption('Compare the measured waveform with its temperature-conditioned healthy reference.')
  await page.getByRole('button', { name: 'Residual' }).click()
  await caption('The residual highlights signal changes after subtracting the fitted healthy reference.', 2800)
  await page.getByRole('link', { name: 'Robustness Laboratory' }).click()
  await page.getByRole('combobox', { name: 'Recorded-signal scenario' }).selectOption('Dropout 6')
  await page.getByText('Fewer than 21 usable paths.').waitFor()
  await caption('With six sensors disabled, AeroTwin abstains because the panel has only 15 usable paths.')
  await page.getByRole('link', { name: 'Model Benchmark' }).click()
  await page.getByRole('heading', { name: 'Cooling-arm model comparison' }).waitFor()
  await caption('At four trained sites, mean position error was 20.6 mm. Prediction sets covered 46 of 46 cooling records.', 3600)
  const video = page.video()
  await context.close()
  await video.saveAs(output)
} finally {
  await browser.close()
}
