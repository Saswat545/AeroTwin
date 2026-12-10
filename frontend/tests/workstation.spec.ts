import { expect, test } from '@playwright/test'

test('recorded acquisition navigation and waveform selection', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/')
  await page.getByRole('link', { name: 'Open Mission Control' }).click()
  await expect(page.getByRole('heading', { name: 'Damage intensity map' })).toBeVisible()
  const id = await page.getByRole('combobox', { name: 'Acquisition' }).inputValue()
  await page.getByRole('button', { name: 'Next acquisition' }).click()
  await expect(page.getByRole('combobox', { name: 'Acquisition' })).not.toHaveValue(id)
  await page.getByRole('link', { name: 'Signal Laboratory' }).click()
  await expect(page.getByRole('heading', { name: 'Short-time Fourier transform' })).toBeVisible()
  await page.getByRole('combobox', { name: 'Sensor path' }).selectOption('2,8')
  await page.getByRole('button', { name: 'Residual' }).click()
  await expect(page.getByRole('button', { name: 'Residual' })).toHaveAttribute('aria-pressed', 'true')
  expect(errors).toEqual([])
})

test('dropout changes the diagnosis and a report downloads', async ({ page }) => {
  await page.goto('/simulation')
  await page.getByRole('combobox', { name: 'Recorded-signal scenario' }).selectOption('Dropout 6')
  await expect(page.getByText('Fewer than 21 usable paths.')).toBeVisible()
  await page.getByRole('link', { name: 'Reports', exact: true }).click()
  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export benchmark' }).click()
  expect((await download).suggestedFilename()).toBe('aerotwin-benchmark.json')
})

test('small viewport exposes navigation and keeps the page within the screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/dashboard')
  await expect(page.getByRole('heading', { name: 'Mission Control' })).toBeVisible()
  await page.getByRole('button', { name: 'Toggle navigation' }).click()
  await page.getByRole('link', { name: 'Dataset Explorer' }).click()
  await expect(page.getByRole('heading', { name: 'Measured acquisitions' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
})

test('switches between continuous and known-site maps and compares matched splits', async ({ page }) => {
  await page.goto('/diagnostics')
  const method = page.getByRole('combobox', { name: 'Localization method' })
  await expect(method).toBeVisible()
  await expect(method).toHaveValue('coordinates')
  await method.selectOption('known')
  await expect(method).toHaveValue('known')
  await expect(page.getByText('Known-site estimate')).toBeVisible()
  await page.getByRole('link', { name: 'Model Benchmark' }).click()
  await page.getByRole('combobox', { name: 'Benchmark split' }).selectOption('published_v1_cooling')
  await expect(page.getByRole('row', { name: /V2 known sites/ })).toBeVisible()
  await expect(page.getByRole('columnheader', { name: 'Mean set size' })).toBeVisible()
})
