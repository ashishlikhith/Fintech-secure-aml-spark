export type ThemeMode = 'light' | 'dark'

export type DispositionStatus = 'new' | 'reviewing' | 'escalated' | 'sar_filed' | 'cleared'

export interface ShapReason {
  feature: string
  label: string
  value: string | number
  shap: number
}

export interface AlertItem {
  tx_id: number
  ts: string
  split: string
  sender_key: string
  receiver_key: string
  from_bank: string
  to_bank: string
  amt_paid: number
  amt_usd: number
  pay_curr: string
  recv_curr: string
  pay_fmt: string
  label: number
  raw_score: number
  calibrated_prob: number
  risk_band: string
  top_reasons: ShapReason[]
  status: DispositionStatus
  status_updated_at: string | null
  note_count: number
}

export interface RoutingDecision {
  route: string
  primary_model: string
  optional_separate_lanes?: string[]
  fallback_model?: string
  alert_mode?: string
  recommended_top_pct?: number
  use_calibrated_prob?: boolean
  reasons?: string[]
  warnings?: string[]
}

export interface OverviewResponse {
  dataset: string
  summary: Record<string, number | string>
  audit: Record<string, number | string>
  splits: Array<{
    split?: string
    name?: string
    window?: string
    transactions?: number
    rows?: number
    positives?: number
    rate?: number
    prevalence?: number
  }>
  total_6_dataset_rows: number
  dataset_count: number
  alert_queue_size: number
  status_counts: Record<DispositionStatus, number>
  headline_models: {
    hi_full_v2: Record<string, any>
    xgboost_v1: Record<string, any>
    tail_period: Record<string, any>
  }
  daily: Array<{
    date: string
    tx_count: number
    positives: number
    rate_pct: number
    volume_usd: number
    is_tail: boolean
  }>
  formats: Array<{
    pay_fmt: string
    tx_count: number
    positives: number
    rate_pct: number
    self_transfers: number
    volume_usd: number
  }>
  currencies: Array<{
    pay_curr: string
    tx_count: number
    positives: number
    rate_pct: number
    volume_usd: number
  }>
  hubs: Array<{
    account_key: string
    tx_count: number
    positives: number
    rate_pct: number
    ach_count: number
    volume_usd: number
  }>
  router_summary: Array<{
    dataset: string
    rows: number
    route: string
    primary_model: string
    mean_psi: number
    sender_recv_overlap_pct: number
    zero_shot_pr_auc: number | null
    zero_shot_roc_auc: number | null
    in_domain_pr_auc: number | null
  }>
}

export interface AlertsResponse {
  items: AlertItem[]
  total: number
  page: number
  page_size: number
}

export interface ThresholdPoint {
  raw_threshold: number
  calibrated_threshold: number
  alerts: number
  alerts_per_day: number
  tp: number
  fp: number
  fn: number
  precision: number
  recall: number
  f1: number
}

export interface ThresholdPreviewResponse {
  selected: ThresholdPoint
  sweep: ThresholdPoint[]
  baseline_rule: ThresholdPoint | null
  default_f1_threshold: number
}

export interface GraphNode {
  id: string
  account_id: number
  bank: string
  short_acct: string
  role: 'sender' | 'receiver' | 'hop1' | 'hop2'
  tx_count: number
  total_usd: number
  has_positive: boolean
}

export interface GraphEdge {
  tx_id: number
  ts: string
  source: string
  target: string
  amt_usd: number
  pay_fmt: string
  pay_curr: string
  label: number
  is_focus: boolean
  hop: number
  is_prior: boolean
}

export interface CaseNote {
  id: number
  tx_id: number
  author: string
  body: string
  created_at: string
}

export interface InvestigateResponse {
  tx: {
    tx_id: number
    ts: string
    sender_key: string
    receiver_key: string
    from_bank: string
    to_bank: string
    amt_paid: number
    amt_recv: number
    pay_curr: string
    recv_curr: string
    pay_fmt: string
    amt_usd: number
    amt_recv_usd: number
    label: number
  }
  alert: Omit<AlertItem, 'status' | 'status_updated_at' | 'note_count'> | null
  features: Record<string, string | number | null>
  graph: { nodes: GraphNode[]; edges: GraphEdge[] }
  timeline: Array<{
    tx_id: number
    ts: string
    sender_key: string
    receiver_key: string
    amt_usd: number
    pay_fmt: string
    pay_curr: string
    label: number
    role: string
    is_focus: boolean
  }>
  disposition: { status: DispositionStatus; updated_at: string | null }
  notes: CaseNote[]
}

export interface SixDatasetRow {
  dataset: string
  role: string
  rows: number
  positives: number
  prevalence_pct: number
  schema_match_pct: number
  single_tx_sender_pct: number | null
  sender_recv_overlap_pct: number | null
  mean_psi: number | null
  tail_drop: boolean
  routing: RoutingDecision
  routed_model: string
  zero_shot_pr_auc: number | null
  zero_shot_lift: number | null
  zero_shot_roc_auc: number | null
  zero_shot_p1000: number | null
  baseline_v1_pr_auc: number | null
  invariant_pr_auc: number | null
  anomaly_pr_auc: number | null
  in_domain_pr_auc: number | null
  in_domain_roc_auc: number | null
  dropped_constant_cols?: number
  caveat: string
}

export interface SamlTypologyRow {
  typology: string
  count: number
  v1_caught: number
  v1_recall_pct: number
  u47_caught: number
  u47_recall_pct: number
  inv_caught: number
  inv_recall_pct: number
}

export interface ModelsResponse {
  summary: {
    best_model: string
    feature_count: number
    splits: Record<string, { window: string; rows: number; positives: number; prevalence: number }>
    models: Array<{
      model: string
      training_seconds: number
      val_selected_threshold: number
      val_best_f1: number
      val_pr_auc: number
      test_normal: Record<string, any>
      test_tail: Record<string, any>
    }>
  }
  curves: Record<string, {
    pr_curve: Array<[number, number] | { recall: number; precision: number }>
    roc_curve: Array<[number, number] | { fpr: number; tpr: number }>
    calibration: Array<{ mean_pred: number; frac_pos: number; count: number }>
    threshold_sweep: ThresholdPoint[]
  }>
  shap_global: {
    model: string
    sample_rows: number
    sample_positives: number
    sample_negatives: number
    features: Array<{ feature: string; label: string; mean_abs_shap: number; gain_share: number }>
  }
  slices: {
    model: string
    slices: Record<string, Array<{
      slice: string
      rows: number
      positives: number
      rate: number
      pr_auc: number | null
      precision: number
      recall: number
      f1: number
      tp: number
      fp: number
      fn: number
    }>>
  }
  v2_comparison: Record<string, any>
  cross_dataset: Record<string, any>
  new3_stress_test: Record<string, any>
  registry: {
    version: string
    feature_sets: Record<string, string[]>
    models: Record<string, { path: string; best_iteration: number; val_pr_auc?: number; val_threshold?: number; feature_set?: string }>
  }
  six_dataset_table: SixDatasetRow[]
  total_6_dataset_rows: number
  saml_typologies: SamlTypologyRow[]
}

export interface SqlPreset {
  id: string
  title: string
  description: string
  sql: string
}

export interface SqlRunResponse {
  columns: string[]
  rows: Array<Array<string | number | null>>
  row_count: number
  truncated: boolean
  elapsed_ms: number
  executed_sql: string
}

export interface ScorerJob {
  job_id: string
  filename: string
  file_size_bytes: number
  status: 'uploaded' | 'queued' | 'running' | 'completed' | 'failed'
  stage: string
  progress_pct: number
  top_pct: number
  rows: number | null
  col_map: Record<string, string> | null
  headers: string[] | null
  sample_rows: string[][] | null
  profile: Record<string, any> | null
  routing: RoutingDecision | null
  metrics: Record<string, any> | null
  dropped_cols: string[] | null
  alert_count: number | null
  error: string | null
  created_at: string
  updated_at: string
}

export interface CsvValidation {
  sample_row_count: number
  column_count: number
  duplicate_headers_renamed: string[]
  missing_by_col: Record<string, number>
  required_auto_matched: boolean
  has_detected_label: boolean
  warnings: string[]
}
