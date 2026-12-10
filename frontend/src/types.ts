export type Acquisition = {
  id: string
  label: string
  timestamp: string
  acquisition_run: string
  temperature_c: number
  frequency_hz: number
  sampling_rate_hz: number
  path_count: number
  damage_mm: [number, number] | null
}
export type Plate = {
  intensity: number[][]
  axis_mm: number[]
  peak_mm: [number, number] | null
  sensor_jackknife_mm: number | null
  paths: { actuator: number; receiver: number; weight: number }[]
}
export type Diagnosis = Acquisition & {
  active_sensors: number[]
  active_paths: number
  status: string
  reason: string
  damage_probability: number | null
  predicted_label: string | null
  prediction_set: string[]
  disagreement: number | null
  class_probabilities: Record<string, number> | null
  map?: Plate
  known_site_map?: Plate
  coordinate_map?: Plate
}
export type Trace = {
  actuator: number
  receiver: number
  time_us: number[]
  raw: number[]
  filtered: number[]
  reference: number[]
  fixed_reference: number[]
  residual: number[]
  envelope: number[]
  frequency_khz: number[]
  spectrum: number[]
  stft: { frequency_khz: number[]; time_us: number[]; magnitude: number[][] }
}
export type Frame = {
  diagnosis: Diagnosis
  scenarios: Record<string, Diagnosis>
  models: Record<string, Diagnosis>
  traces: Trace[]
}
export type Index = {
  dataset: string
  sensors: Record<string, [number, number]>
  measurements: Acquisition[]
  models: string[]
  primary_model?: string
}
export type Metrics = {
  n: number
  auroc: number | null
  auprc: number | null
  macro_f1: number
  ece: number
  fnr: number | null
  fpr: number | null
  conformal_coverage: number
  covered?: number
  mean_set_size?: number
  coverage_by_outcome?: Record<string, { n: number; covered: number }>
  acceptance: number
  selective_error: number | null
  risk_coverage: { coverage: number; risk: number }[]
  confusion_matrix: number[][]
  auroc_conditional_interval?: number[]
}
export type Benchmark = {
  labels: string[]
  source: string
  partitions: Record<string, Acquisition[]>
  models: Record<string, Metrics>
  primary_model?: string
  condition_matrix?: Record<string, Record<string, Metrics>>
  localization_comparison?: Record<string, Record<string, {
    n: number; localized: number; mean_mm: number | null; fraction_within_50_mm: number | null
  }>>
  calibration?: { nominal_coverage: number; counts: Record<string, number>; source: string }
  robustness: Record<string, Pick<Metrics, 'auroc' | 'acceptance' | 'conformal_coverage'>>
  temperature_shift: Metrics
  independent_healthy_cycle: Metrics
  unseen_positions: { held_out: string; n: number; auroc: number; localization_mean_mm: number; coordinate_regression_mean_mm?: number }[]
  localization: { n: number; mean_mm: number; median_mm: number }
  efficiency: Record<string, number | Record<string, number>>
  neural_baselines?: Record<string, Metrics>
}
