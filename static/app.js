let allRaces = [];
let currentFilter = "all";
let currentPrediction = null;
let currentRacePayload = null;
let lastStatusData = null;
let currentLang = localStorage.getItem("kra_lang") || "en";
let compactMode = false;

const I18N = {
  en: {
    lang_btn: "🌐 한국어",
    brand_sub: "한국마사회 경마 예측 시스템",
    brand_desc: "ML Win & Top-3 Probability Engine • Seoul • Busan-Gyeongnam • Jeju • Yeongcheon",
    btn_retrain: "Retrain Model",
    btn_retraining: "Retraining...",
    tab_predictions: "Race Predictions",
    tab_kra: "Real KRA Data & Sync (data.go.kr)",
    tab_upload: "What-If Simulator",
    tab_diagnostics: "Model Diagnostics",
    demo_notice_html: "<strong>Demo Mode:</strong> Showing sample KRA races. Once you have your free <code>data.go.kr</code> API key, sync real KRA history and load live race days in one click.",
    btn_connect_real: "Connect Real KRA Data",
    track_all: "All Tracks",
    track_seoul: "Seoul (서울)",
    track_busan: "Busan-Gyeongnam (부경)",
    track_yeongcheon: "Yeongcheon (영천)",
    track_jeju: "Jeju (제주)",
    label_select_race: "Select Race:",
    table_title: "Runner Win & Top-3 Probabilities",
    table_sub: "Sorted by predicted win probability. Positive EV (≥ 1.10) highlights potential value picks vs market odds.",
    btn_whatif: "Edit / What-If Simulation",
    btn_compact: "📱 Compact Top-5",
    btn_compact_off: "📋 Full Table",
    btn_morning_refresh: "☀️ Race-Morning Refresh (Entries/Track)",
    diag_track_title: "By-Track Validation Performance & ROI (Held-Out OOF)",
    diag_track_desc: "Chronological out-of-fold validation split (last 20% of dates). Dedicated Jeju model vs. Thoroughbred model.",
    th_track: "Track",
    th_races: "Val Races",
    th_win_hit: "Top-1 Win %",
    th_place_hit: "Top-1 Place %",
    th_roi: "Flat-Bet ROI",
    th_logloss: "LogLoss",
    diag_grade_title: "Automated Live Prediction vs. Actual Result Log",
    th_date: "Date",
    th_race: "Race",
    th_pick1: "Predicted #1",
    th_actual: "Actual Winner",
    th_result: "Result",
    quick_odds_label: "⚡ Quick Live Odds (Gate 1 → N):",
    quick_odds_ph: "Type or paste win odds in gate order (e.g. 2.4 5.8 11.2 4.5 ...)",
    btn_apply_odds: "Apply Live Odds",
    btn_clear_odds: "Clear",
    th_rank: "Rank",
    th_gate: "Gate",
    th_horse: "Horse / Bloodline (마명·혈통)",
    th_style: "Style (전개)",
    th_sectionals: "S1F / G3F / G1F · 1C-4C · Time",
    th_train: "Fitness (/100)",
    th_jk: "Jockey / Trainer",
    th_rating: "Rating",
    th_wt: "Wt (부담)",
    th_win: "Win % (단승)",
    th_top3: "Top-3 % (연승)",
    th_odds: "Fair / Mkt",
    th_ev: "EV / Edge",
    th_factors: "Key Factors",
    exotic_quinella_title: 'Top Quinella <span class="ko-tag">복승 (1-2 Any Order)</span>',
    exotic_exacta_title: 'Top Exacta <span class="ko-tag">쌍승 (1st → 2nd Exact)</span>',
    exotic_trifecta_title: 'Top Trifecta Box <span class="ko-tag">삼복승 (Top 3 Any Order)</span>',
    step1_tag: "STEP 1",
    step1_title: "Connect data.go.kr Service Key",
    step1_desc: "Save your KRA Open API key once locally. It powers both historical results (<code>API214_1</code>) and live racecards (<code>API26_2</code>).",
    label_api_key: "data.go.kr Service Key",
    ph_api_key: "Paste your Encoding or Decoding serviceKey...",
    btn_save_key: "Save Key",
    btn_test_key: "Test Connection",
    setup_guide_html: "<strong>Quick Setup on data.go.kr (free):</strong><ol><li>Request access (활용신청) to <strong>한국마사회_경주성적표</strong> (<code>API214_1</code>) and <strong>한국마사회_출전표 상세정보</strong> (<code>API26_2</code>).</li><li>Copy your <em>일반 인증키</em> from <em>마이페이지 → 오픈API → 개발계정</em> and paste it above.</li><li>Wait ~10–30 min if the key was just issued, then click <strong>Test Connection</strong>.</li></ol>",
    step2_tag: "STEP 2",
    step2_title: "Sync Real Results & Auto-Update Model",
    step2_desc: "Downloads finished KRA races into local SQLite and retrains the ML model. When today's races finish, sync to immediately update next week's predictions.",
    btn_sync_7: "Sync Today & Last 7 Days",
    btn_sync_30: "Sync Last 30 Days",
    btn_sync_90: "Sync Last 90 Days",
    btn_sync_365: "Sync 1 Year (Incremental)",
    btn_sync_1095: "🔥 Sync 3 Years (Max ~1095d)",
    th_brier: "Brier",
    autosync_label_html: "<strong>Auto-Sync after race days</strong> — Check every 30 min for newly finished races, retrain model, and refresh next week's schedule automatically.",
    step3_tag: "STEP 3",
    step3_title: "Load Real Upcoming Race Day (All Races)",
    step3_desc: "Loads every scheduled race (R1–R12) for a real KRA race day into the Race Predictions tab using your trained model.",
    label_upcoming_days: "Upcoming KRA Race Days",
    label_custom_date: "Or Custom Date (YYYYMMDD)",
    label_racecourse: "Racecourse (경마장)",
    opt_all_tracks: "All Active Tracks",
    btn_load_day: "Load Full Race Day",
    single_title: "Single Race Fetch",
    single_desc: "Fetch one specific KRA racecard by track, date, and race number.",
    label_track: "Track",
    label_date: "Date (YYYYMMDD)",
    label_rcno: "Race #",
    btn_fetch_single: "Fetch Single Race",
    btn_import_hist_csv: "Import Historical Results CSV & Train",
    csv_up_title: "Upload Upcoming Racecard CSV",
    csv_up_desc: "Supports English or Korean headers (<code>chul_no/마번</code>, <code>hr_name/마명</code>, <code>rating/레이팅</code>, <code>wg_budam/부담중량</code>, <code>jk_name/기수</code>, <code>tr_name/조교사</code>, <code>win_odds/단승배당</code>).",
    label_csv_file: "CSV File",
    label_dist: "Distance (m)",
    label_cond: "Track Condition",
    label_grade: "Grade",
    btn_upload_pred: "Upload & Predict",
    btn_dl_tpl: "Download CSV Template",
    label_weather: "Weather (날씨)",
    label_moisture: "Moisture % (함수율)",
    whatif_title: "What-If Race Simulator",
    whatif_desc: "Test different weather, track moisture, odds, weights, or ratings on the currently loaded race—no files needed.",
    btn_run_whatif: "Run What-If Prediction",
    diag_fi_title: "Top Feature Importances (Pre-Race Win Model — Permutation Importance)",
    diag_fi_desc: "Measured on untouched holdout races (last 20% of dates, pre-race features only, zero data leakage).",
    diag_audit_title: "🛡️ Anti-Leakage & Overfitting Audit (Strict 3-Way Time Split)",
    diag_audit_desc: "65% Train / 15% Calibration / 20% Untouched Holdout. Primary accuracy uses Pre-Race Features Only (no closing odds) with strict point-in-time (dt < rc_date) and scratched-horse filtering.",
    diag_train_title: "Training Dataset & Architecture",
    footer_text: "KRA RaceIQ • For analytics & educational use. Predictions are probabilistic estimates and do not guarantee wagering outcomes.",
    // Dynamic strings
    mode_demo: "DEMO DATA (Connect data.go.kr)",
    mode_real: (n) => `REAL KRA DATA • ${n} races`,
    key_saved: "(Key saved locally)",
    key_unset: "(Not set yet)",
    db_races: "Real KRA Races Stored",
    db_range: "Real Data Range",
    db_last_sync: "Last Sync",
    db_none: "None yet",
    db_never: "Never synced yet",
    kpi_top1_win: "Top-1 Win Accuracy",
    kpi_top1_win_sub: (n) => `Validated on ${n} held-out races`,
    kpi_top1_place: "Top-1 Finish in Top 3",
    kpi_top1_place_sub: "Model's #1 pick placing 1st–3rd",
    kpi_top3_prec: "Top-3 Overlap Precision",
    kpi_top3_prec_sub: "Avg overlap of predicted vs actual Top-3",
    kpi_brier: "Win Brier / Log Loss",
    kpi_brier_sub: (ll) => `Log Loss: ${ll} (lower is better)`,
    sum_source: "Data Source",
    sum_source_real: "Real KRA History (SQLite)",
    sum_source_demo: "Synthetic Demo Dataset",
    sum_arch: "Model Architecture",
    sum_races: "Training Races",
    sum_date: "Date Range",
    sum_tracks: "Tracks Covered",
    kpi_win_pick: "Model #1 Win Pick",
    kpi_val_pick: "Best Value Pick (EV ≥ 1.10)",
    kpi_no_edge: "No Clear Edge",
    kpi_no_edge_sub: "Market odds aligned with model",
    kpi_quinella: "Top Quinella (복승)",
    kpi_trifecta: "Top Trifecta Box (삼복승)",
    est_hit: "Est. Hit Prob",
    fair_label: "Fair",
    mkt_label: "Mkt",
    runners_unit: "Runners",
    wi_headers: ["Gate", "Horse / Jockey", "Corner Order (1C-2C-3C-4C)", "Rating", "Wt(kg)", "Odds"],
    wi_corner_note: "✓ <strong>Corner Positions (1C · 2C · 3C · 4C) Enabled</strong> — Edit any horse's corner order to simulate pace",
    banker_title: "🎯 Anchor / Banker 3-Way Builder (축마 잡고 3방)",
    banker_desc: "Pick your anchor horse (축마) to auto-generate 3-way combinations for Win, Quinella, Trio, and Exact Trifecta.",
    banker_label: "Anchor Horse (축마):",
    dark_horse_title: "🔥 Dark Horse / Upset Watch (복병마 · 고배당 추천)",
    dark_horse_desc: "Non-favorites (#4+) with hidden pace, jockey upgrade, weight, or EV signals likely to pay out big.",
    exotic_exact_trifecta_title: 'Top Exact Trifecta <span class="ko-tag">삼쌍승 (1st → 2nd → 3rd Exact)</span>',
    diag_staking_title: "Staking Strategy ROI & Distance / Field-Size Breakdown (Held-Out OOF)",
    th_dist_cat: "Distance Category",
    th_field_size: "Field Size",
  },
  ko: {
    lang_btn: "🌐 English",
    brand_sub: "한국마사회 경마 AI 예측 시스템",
    brand_desc: "단승·연승 머신러닝 확률 예측 엔진 • 서울 • 부경 • 제주 • 영천",
    btn_retrain: "모델 재학습",
    btn_retraining: "재학습 중...",
    tab_predictions: "경주 예측",
    tab_kra: "실제 KRA 데이터 동기화 (공공데이터포털)",
    tab_upload: "가상 시뮬레이션",
    tab_diagnostics: "모델 성능 분석",
    demo_notice_html: "<strong>데모 모드:</strong> 현재 예시 경주가 표시되고 있습니다. <code>data.go.kr</code> 무료 인증키를 연결하면 실제 KRA 과거 성적 학습 및 실시간 출주표 예측으로 즉시 전환됩니다.",
    btn_connect_real: "실제 KRA 데이터 연결",
    track_all: "전체 경마장",
    track_seoul: "서울",
    track_busan: "부산·경남 (부경)",
    track_yeongcheon: "영천",
    track_jeju: "제주",
    label_select_race: "경주 선택:",
    table_title: "출주마 단승·연승(Top-3) 예측 확률",
    table_sub: "예측 우승 확률 순으로 정렬됩니다. 기대값(EV ≥ 1.10)은 배당 대비 가치가 높은 추천마를 표시합니다.",
    btn_whatif: "조건 수정 / 시뮬레이션",
    btn_compact: "📱 모바일 Top-5 요약",
    btn_compact_off: "📋 전체 표 보기",
    btn_morning_refresh: "☀️ 당일 아침 새로고침 (출전표·주로)",
    diag_track_title: "경마장별 검증 적중률 및 ROI (OOF 백테스트)",
    diag_track_desc: "최근 20% 기간의 미래 누수 없는 검증 결과입니다. 제주 전용 모델과 서울·부경·영천 서러브레드 모델을 분리 학습합니다.",
    th_track: "경마장",
    th_races: "검증 경주",
    th_win_hit: "1순위 단승 %",
    th_place_hit: "1순위 연승 %",
    th_roi: "균등베팅 ROI",
    th_logloss: "LogLoss",
    diag_grade_title: "실시간 예측 vs 실제 경주 결과 자동 채점 기록",
    th_date: "일자",
    th_race: "경주",
    th_pick1: "모델 1순위 예측",
    th_actual: "실제 우승마",
    th_result: "채점 결과",
    quick_odds_label: "⚡ 실시간 단승 배당 입력 (1번~N번):",
    quick_odds_ph: "게이트 순으로 단승 배당 입력 (예: 2.4 5.8 11.2 4.5 ...)",
    btn_apply_odds: "배당 반영",
    btn_clear_odds: "초기화",
    th_rank: "예측순위",
    th_gate: "게이트",
    th_horse: "마명 / 말혈통 (부마)",
    th_style: "전개 스타일",
    th_sectionals: "S1F·G3F·G1F / 1C-4C · 기록",
    th_train: "컨디션 (/100)",
    th_jk: "기수 / 조교사",
    th_rating: "레이팅",
    th_wt: "부담중량",
    th_win: "단승 확률 (%)",
    th_top3: "연승(3위내) %",
    th_odds: "적정 / 배당",
    th_ev: "기대값 (EV)",
    th_factors: "핵심 분석 요인",
    exotic_quinella_title: '추천 복승 <span class="ko-tag">1·2위 순서 무관</span>',
    exotic_exacta_title: '추천 쌍승 <span class="ko-tag">1위 → 2위 순서 적중</span>',
    exotic_trifecta_title: '추천 삼복승 <span class="ko-tag">1·2·3위 순서 무관</span>',
    step1_tag: "1단계",
    step1_title: "공공데이터포털(data.go.kr) 인증키 연결",
    step1_desc: "KRA 오픈 API 인증키를 한 번만 저장하면 과거 경주성적표(<code>API214_1</code>)와 실시간 출전표(<code>API26_2</code>)를 모두 불러올 수 있습니다.",
    label_api_key: "data.go.kr 일반 인증키",
    ph_api_key: "인코딩 또는 디코딩 인증키를 붙여넣으세요...",
    btn_save_key: "인증키 저장",
    btn_test_key: "연결 테스트",
    setup_guide_html: "<strong>공공데이터포털(data.go.kr) 무료 발급 안내:</strong><ol><li><strong>한국마사회_경주성적표</strong>(<code>API214_1</code>)와 <strong>한국마사회_출전표 상세정보</strong>(<code>API26_2</code>)를 검색해 <strong>활용신청</strong>하세요 (자동 승인).</li><li><em>마이페이지 → 오픈API → 개발계정</em>에서 <em>일반 인증키</em>를 복사해 위에 붙여넣으세요.</li><li>신규 발급 키는 10~30분 후 활성화됩니다. 이후 <strong>연결 테스트</strong>를 눌러 확인하세요.</li></ol>",
    step2_tag: "2단계",
    step2_title: "실제 경주 결과 동기화 및 자동 재학습",
    step2_desc: "종료된 KRA 경주 성적을 로컬 DB(SQLite)에 누적 저장하고 모델을 재학습합니다. 오늘 경주가 끝나면 동기화하여 다음 주 경주 예측에 즉시 반영하세요.",
    btn_sync_7: "오늘 및 최근 7일 동기화",
    btn_sync_30: "최근 30일 동기화",
    btn_sync_90: "최근 90일 동기화",
    btn_sync_365: "최근 1년 누적 동기화 (중복제외)",
    btn_sync_1095: "🔥 최근 3년 전체 동기화 (최대)",
    th_brier: "브라이어",
    autosync_label_html: "<strong>경주일 자동 동기화</strong> — 30분마다 새로 종료된 경주 결과를 자동 확인하여 DB 업데이트, 모델 재학습 및 다음 주 경주 예측을 최신화합니다.",
    step3_tag: "3단계",
    step3_title: "실제 예정 경주 전체 불러오기 (1R~12R)",
    step3_desc: "실제 KRA 경주일의 모든 경주를 한 번에 불러와 학습된 모델로 즉시 예측합니다.",
    label_upcoming_days: "예정된 KRA 경주일",
    label_custom_date: "또는 직접 날짜 입력 (YYYYMMDD)",
    label_racecourse: "경마장 선택",
    opt_all_tracks: "전체 운영 경마장",
    btn_load_day: "해당 경주일 전체 불러오기",
    single_title: "단일 경주 조회",
    single_desc: "경마장, 날짜, 경주번호를 지정해 특정 경주 1개만 바로 불러옵니다.",
    label_track: "경마장",
    label_date: "경주일자 (YYYYMMDD)",
    label_rcno: "경주번호",
    btn_fetch_single: "단일 경주 불러오기",
    btn_import_hist_csv: "과거 성적 CSV 가져오기 및 학습",
    csv_up_title: "출전표 CSV 업로드 예측",
    csv_up_desc: "한글·영문 헤더 모두 지원합니다 (<code>마번/chul_no</code>, <code>마명/hr_name</code>, <code>레이팅/rating</code>, <code>부담중량/wg_budam</code>, <code>기수/jk_name</code>, <code>조교사/tr_name</code>, <code>단승배당/win_odds</code>).",
    label_csv_file: "CSV 파일 선택",
    label_dist: "경주 거리 (m)",
    label_cond: "주로 상태",
    label_grade: "경주 등급",
    btn_upload_pred: "업로드 및 예측 실행",
    btn_dl_tpl: "CSV 템플릿 다운로드",
    label_weather: "날씨",
    label_moisture: "함수율 (%)",
    whatif_title: "가상 조건 시뮬레이터 (What-If)",
    whatif_desc: "파일 업로드 없이 현재 경주의 날씨, 함수율, 배당률, 부담중량, 레이팅을 직접 바꿔 예측 변화를 확인하세요.",
    btn_run_whatif: "수정 조건으로 재예측",
    diag_fi_title: "주요 예측 변수 중요도 (경주 전 순수 모델 — 순열 중요도)",
    diag_fi_desc: "마감 배당 제외 · 최근 20% 미접촉 검증 경주에서 측정한 순수 경주 전 변수 중요도입니다.",
    diag_audit_title: "🛡️ 데이터 누수 · 과적합 자체 감사 (엄격한 3분할 시간 검증)",
    diag_audit_desc: "학습 65% / 보정 15% / 완전 미접촉 테스트 20% 시간순 분할. 마감 배당 제외(경주 전 데이터만 사용), 출주 취소마 자동 제외, 시점 차단(dt < 경주일)이 적용됩니다.",
    diag_train_title: "학습 데이터셋 및 모델 구조",
    footer_text: "KRA RaceIQ • 데이터 분석 및 학습 참고용 시스템입니다. 모든 예측은 확률적 추정치이며 실제 베팅 결과를 보장하지 않습니다.",
    // Dynamic strings
    mode_demo: "데모 데이터 (data.go.kr 연결 필요)",
    mode_real: (n) => `실제 KRA 데이터 • ${n}개 경주`,
    key_saved: "(인증키 저장됨)",
    key_unset: "(미등록)",
    db_races: "저장된 실제 KRA 경주",
    db_range: "실제 데이터 기간",
    db_last_sync: "최근 동기화",
    db_none: "없음",
    db_never: "동기화 기록 없음",
    kpi_top1_win: "1순위 단승 적중률",
    kpi_top1_win_sub: (n) => `검증 경주 ${n}개 기준`,
    kpi_top1_place: "1순위 연승(3위내) 적중률",
    kpi_top1_place_sub: "모델 1순위 마필의 1~3위 입상 비율",
    kpi_top3_prec: "Top-3 예측 일치율",
    kpi_top3_prec_sub: "예측 상위 3두와 실제 1~3위 평균 일치율",
    kpi_brier: "단승 브라이어 / 로그손실",
    kpi_brier_sub: (ll) => `로그 손실: ${ll} (낮을수록 정확)`,
    sum_source: "데이터 출처",
    sum_source_real: "실제 KRA 과거 성적 (SQLite)",
    sum_source_demo: "가상 데모 데이터셋",
    sum_arch: "모델 아키텍처",
    sum_races: "학습 경주 수",
    sum_date: "학습 기간",
    sum_tracks: "포함 경마장",
    kpi_win_pick: "모델 1순위 우승 예상마",
    kpi_val_pick: "최고 기대값 추천마 (EV ≥ 1.10)",
    kpi_no_edge: "뚜렷한 저평가마 없음",
    kpi_no_edge_sub: "시장 배당과 모델 확률이 유사함",
    kpi_quinella: "최상위 복승 조합",
    kpi_trifecta: "최상위 삼복승 조합",
    est_hit: "예상 적중률",
    fair_label: "적정",
    mkt_label: "배당",
    runners_unit: "두 출전",
    wi_headers: ["게이트", "마명 / 기수", "코너 순위 (1C-2C-3C-4C)", "레이팅", "부담", "배당"],
    wi_corner_note: "✓ <strong>코너 통과 순위 반영 (1C · 2C · 3C · 4C 보정)</strong> — Corner Positions (1C–4C) Enabled",
    banker_title: "🎯 축마 잡고 3방 조합기 (단승 · 복승 · 삼복승 · 삼쌍승)",
    banker_desc: "축마(Key Horse)를 선택하면 하빌(Harville) 확률 기준으로 단승·복승 3방·삼복승 3방·삼쌍승 3방 조합을 즉시 생성합니다.",
    banker_label: "축마 선택:",
    dark_horse_title: "🔥 복병마 · 배당 터질 것 같은 말 (이유와 설명)",
    dark_horse_desc: "모델 4순위 이하 비인기마 중 전개 이점·기수 업그레이드·감량·기대값(EV) 등 이변 신호가 포착된 고배당 후보입니다.",
    exotic_exact_trifecta_title: '최상위 삼쌍승 <span class="ko-tag">1·2·3착 순서 적중</span>',
    diag_staking_title: "베팅 전략별 ROI 및 거리별 · 편성 규모별 검증 성능 (OOF)",
    th_dist_cat: "거리 구분",
    th_field_size: "출주 두수",
  },
};

const TRACK_CHAR_KO = {
  1: "직선 400m • 급한 코너 • 선행/선입 및 안쪽 게이트 유리",
  2: "직선 320m • 소형 주로 • 초반 스피드(선행) 및 부담중량 영향 큼",
  3: "직선 500m 장거리 • 깊은 모래 • 추입/선입 막판 탄력 강세",
  4: "직선 450m • 완만한 광폭 코너 • 균형 전개, 선입마 유리",
};

function t(key) {
  return I18N[currentLang][key] ?? I18N.en[key] ?? key;
}

function translateFactor(tag) {
  if (currentLang !== "ko") return tag;
  return tag
    .replace("Lone Speed (단독선행)", "단독 선행 유리")
    .replace("Pace Fits Closer (추입유리)", "하이페이스 추입 유리")
    .replace("Track Fit", "주로 적성")
    .replace("Wet Speed", "함수율 선행 유리")
    .replace("Sharp Training", "훈련 상태 우수")
    .replace("Strong Bloodline (혈통)", "우수 혈통(부마)")
    .replace("Top Rating", "최상위 레이팅")
    .replace("Hot Form", "최근 성적 우수")
    .replace("Top Jockey", "상위 기수")
    .replace("Distance Fit (거리적성)", "거리 적성 우수")
    .replace("Inside Gate Edge", "안쪽 게이트 이점")
    .replace("Balanced Profile", "균형 잡힌 전력")
    .replace("d off", "일 휴양");
}

function applyStaticTranslations() {
  document.documentElement.lang = currentLang;
  document.getElementById("btn-lang-toggle").textContent = t("lang_btn");

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    const val = t(key);
    if (typeof val === "string") el.textContent = val;
  });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const key = el.getAttribute("data-i18n-html");
    const val = t(key);
    if (typeof val === "string") el.innerHTML = val;
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    const val = t(key);
    if (typeof val === "string") el.setAttribute("placeholder", val);
  });

  if (lastStatusData) renderStatus(lastStatusData);
  if (allRaces.length > 0) populateRaceSelect(false);
  if (currentPrediction) renderPrediction(currentPrediction);
}

async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function showMsg(elId, text, isSuccess = false) {
  const el = document.getElementById(elId);
  el.textContent = text;
  el.className = isSuccess ? "alert success" : "alert";
}

function hideMsg(elId) {
  document.getElementById(elId).className = "alert hidden";
}

function switchTab(tabId) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
}

function renderStatus(statusData) {
  lastStatusData = statusData;
  const m = statusData.metrics;
  const s = statusData.training_summary;
  const hs = statusData.history_stats || { total_races: 0, total_entries: 0 };
  const isReal = s.data_source === "real";

  const modePill = document.getElementById("data-mode-pill");
  const isLiveRaces = statusData.active_race_mode === "live";
  if (statusData.syncing) {
    modePill.textContent = currentLang === "ko"
      ? "실제 KRA 데이터 동기화 중..."
      : "Syncing real KRA data...";
    modePill.className = "status-pill warn";
  } else if (isReal) {
    modePill.textContent = t("mode_real")(hs.total_races);
    modePill.className = "status-pill";
  } else if (isLiveRaces) {
    modePill.textContent = currentLang === "ko"
      ? "실제 경주 로드됨 • 과거성적 동기화 필요"
      : "LIVE KRA RACES • Sync History";
    modePill.className = "status-pill";
  } else {
    modePill.textContent = t("mode_demo");
    modePill.className = "status-pill warn";
  }

  document.getElementById("demo-notice").classList.toggle(
    "hidden",
    isReal || isLiveRaces || statusData.syncing
  );

  if (isReal) {
    document.getElementById("model-status-pill").textContent =
      currentLang === "ko"
        ? `실제 KRA 검증(${m.val_races}R): 단승 ${m.top1_win_accuracy}% | 연승 ${m.top1_place_accuracy}%`
        : `Real KRA OOF (${m.val_races}R): Win ${m.top1_win_accuracy}% | Place ${m.top1_place_accuracy}%`;
  } else {
    document.getElementById("model-status-pill").textContent =
      currentLang === "ko"
        ? "실제 KRA 데이터 동기화 대기 중 (데모 수치 미표시)"
        : "Awaiting Real KRA Sync (Demo Metrics Hidden)";
  }

  const keyBadge = document.getElementById("key-saved-badge");
  if (keyBadge) {
    keyBadge.textContent = statusData.has_saved_kra_key ? t("key_saved") : t("key_unset");
    keyBadge.style.color = statusData.has_saved_kra_key ? "#4ade80" : "#fbbf24";
  }

  const autoChk = document.getElementById("chk-auto-sync");
  if (autoChk) autoChk.checked = Boolean(statusData.auto_sync_enabled);

  const dbBox = document.getElementById("db-stats-box");
  if (dbBox) {
    const lastSyncText = hs.last_sync
      ? `${hs.last_sync.synced_at} (+${hs.last_sync.races_added})`
      : t("db_never");
    dbBox.innerHTML = `
      <div class="summary-item">
        <div class="kpi-label">${t("db_races")}</div>
        <strong>${hs.total_races} (${hs.total_entries})</strong>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${t("db_range")}</div>
        <strong>${hs.min_date && hs.max_date ? `${hs.min_date} ~ ${hs.max_date}` : t("db_none")}</strong>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${t("db_last_sync")}</div>
        <strong>${lastSyncText}</strong>
      </div>
    `;
  }

  if (statusData.upcoming_kra_dates && statusData.upcoming_kra_dates.length > 0) {
    const presetSel = document.getElementById("sched-date-preset");
    const prevVal = presetSel.value;
    presetSel.innerHTML = statusData.upcoming_kra_dates
      .map((d) => `<option value="${d.rc_date}">${d.label} — ${d.tracks.join(" / ")}</option>`)
      .join("");
    if (prevVal) presetSel.value = prevVal;
    const firstDate = statusData.upcoming_kra_dates[0].rc_date;
    if (!document.getElementById("sched-date").value) {
      document.getElementById("sched-date").value = firstDate;
    }
    document.getElementById("kra-date").value = firstDate;
  }

  if (!isReal) {
    const errNote = statusData.last_sync_error
      ? `<div class="kpi-sub" style="color:#fca5a5;margin-top:6px">${currentLang === "ko" ? "동기화 오류:" : "Last sync error:"} ${statusData.last_sync_error}</div>`
      : "";
    const waitHtml = `
      <div class="kpi-card" style="grid-column: 1 / -1; border-color: rgba(245, 158, 11, 0.4);">
        <div class="kpi-label">${currentLang === "ko" ? "실제 KRA 데이터 검증 대기 중" : "Real KRA Validation Pending"}</div>
        <div class="kpi-value" style="font-size:16px;color:#fbbf24">
          ${statusData.syncing
            ? (currentLang === "ko"
                ? "실제 KRA 과거 경주 동기화 중입니다. 완료되면 실제 검증 정확도만 표시됩니다."
                : "Syncing real KRA history... Real out-of-sample accuracy will appear automatically.")
            : (currentLang === "ko"
                ? "데모 정확도는 표시하지 않습니다. '실제 KRA 데이터 동기화' 탭에서 과거 경주를 동기화해 주세요. (data.go.kr 일일 한도 초과 시 자정 00:00 KST 초기화)"
                : "Demo accuracy is hidden. Sync real KRA history in Tab 2 to see real validation metrics. (data.go.kr daily quota resets at 00:00 KST)")}
        </div>
        ${errNote}
      </div>`;
    document.getElementById("diag-kpis").innerHTML = waitHtml;
    document.getElementById("fi-chart").innerHTML = `<div class="muted">${currentLang === "ko" ? "실제 KRA 데이터 동기화 완료 후 표시됩니다." : "Available after real KRA sync completes."}</div>`;
    const btBodyEmpty = document.getElementById("by-track-tbody");
    if (btBodyEmpty) btBodyEmpty.innerHTML = `<tr><td colspan="7" class="muted">-</td></tr>`;
    const roiGridEmpty = document.getElementById("staking-roi-grid");
    if (roiGridEmpty) roiGridEmpty.innerHTML = "";
    const bdEmpty = document.getElementById("by-dist-tbody");
    if (bdEmpty) bdEmpty.innerHTML = `<tr><td colspan="5" class="muted">-</td></tr>`;
    const bfEmpty = document.getElementById("by-field-tbody");
    if (bfEmpty) bfEmpty.innerHTML = `<tr><td colspan="5" class="muted">-</td></tr>`;
    document.getElementById("training-summary").innerHTML = `
      <div class="summary-item"><div class="kpi-label">${t("sum_source")}</div><strong>${statusData.syncing ? (currentLang === "ko" ? "실제 KRA 데이터 동기화 중..." : "Syncing Real KRA Data...") : (currentLang === "ko" ? "동기화 필요 (Tab 2)" : "Not synced yet (see Tab 2)")}</strong></div>`;
    if (statusData.last_sync_error) {
      showMsg("sync-msg", statusData.last_sync_error, false);
    }
    return;
  }

  document.getElementById("diag-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_top1_win")}</div>
      <div class="kpi-value" style="color:#4ade80">${m.top1_win_accuracy}%</div>
      <div class="kpi-sub">${t("kpi_top1_win_sub")(m.val_races)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_top1_place")}</div>
      <div class="kpi-value" style="color:#60a5fa">${m.top1_place_accuracy}%</div>
      <div class="kpi-sub">${t("kpi_top1_place_sub")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_top3_prec")}</div>
      <div class="kpi-value">${m.top3_precision}%</div>
      <div class="kpi-sub">${t("kpi_top3_prec_sub")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_brier")}</div>
      <div class="kpi-value">${m.win_brier_score}</div>
      <div class="kpi-sub">${t("kpi_brier_sub")(m.win_log_loss)}${m.market_baseline_log_loss ? ` • Mkt: ${m.market_baseline_log_loss}` : ""}</div>
    </div>
  `;

  const auditGrid = document.getElementById("leakage-audit-grid");
  if (auditGrid) {
    const gap = m.overfit_gap_pct ?? 0;
    const gapColor = gap <= 8 ? "#4ade80" : gap <= 15 ? "#fbbf24" : "#fca5a5";
    const gapLabel = gap <= 8
      ? (currentLang === "ko" ? "정상 (과적합 낮음)" : "Healthy (Low Overfit)")
      : gap <= 15
        ? (currentLang === "ko" ? "주의 (약간 과적합)" : "Moderate Gap")
        : (currentLang === "ko" ? "과적합 경고" : "Watch Overfitting");
    auditGrid.innerHTML = `
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? "순수 경주 전 테스트 (마감배당 제외)" : "Pre-Race Only Holdout (No Closing Odds)"}</div>
        <strong style="color:#4ade80">${m.top1_win_accuracy}% Win / ${m.top1_place_accuracy}% Place</strong>
        <div class="muted" style="font-size:11px">${m.holdout_date_range || ""} (${m.val_races}R)</div>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? "과적합 점검 (학습 vs 미접촉 테스트)" : "Overfitting Check (Train vs. Holdout)"}</div>
        <strong style="color:${gapColor}">${m.train_win_accuracy ?? "-"}% → ${m.top1_win_accuracy}% (${gap >= 0 ? "+" : ""}${gap}%p)</strong>
        <div class="muted" style="font-size:11px">${gapLabel}</div>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? "마감 배당 포함 비교 vs 시장 인기1위" : "With Closing Odds vs. Market Favorite"}</div>
        <strong>${m.with_odds_win_accuracy ?? "-"}% Win (Mkt: ${m.market_baseline_win_pct ?? "-"}%)</strong>
        <div class="muted" style="font-size:11px">LogLoss: ${m.with_odds_log_loss ?? "-"} vs Mkt ${m.market_baseline_log_loss ?? "-"}</div>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? "미래 누수 · 취소마 차단 상태" : "Point-in-Time & Scratched Guard"}</div>
        <strong style="color:#60a5fa">${currentLang === "ko" ? "✅ 활성 (dt < 경주일 · 취소마 제외)" : "✅ Active (dt < rc_date • Scratched Filtered)"}</strong>
        <div class="muted" style="font-size:11px">${currentLang === "ko" ? "경기 전·후 재실행 시 결과 100% 동일" : "Before/After race replay stays 100% identical"}</div>
      </div>
    `;
  }

  const maxImp = Math.max(...statusData.feature_importances.map((f) => f.importance), 1);
  document.getElementById("fi-chart").innerHTML = statusData.feature_importances
    .map(
      (f) => `
      <div class="fi-row">
        <div>${f.label}</div>
        <div class="bar-bg" style="height:10px;margin:0">
          <div class="bar-fill" style="width:${(f.importance / maxImp) * 100}%"></div>
        </div>
        <div style="text-align:right;font-weight:700">${f.importance}%</div>
      </div>`
    )
    .join("");

  // By-Track Performance & ROI Table
  const btBody = document.getElementById("by-track-tbody");
  if (btBody) {
    const btRows = m.by_track || [];
    btBody.innerHTML = btRows.length
      ? btRows
          .map((row) => {
            const roiStr = row.roi_pct !== null && row.roi_pct !== undefined
              ? `${row.roi_pct >= 0 ? "+" : ""}${row.roi_pct}%`
              : "-";
            const roiColor = row.roi_pct > 0 ? "#4ade80" : row.roi_pct < 0 ? "#fca5a5" : "var(--muted)";
            return `
              <tr>
                <td><strong>${currentLang === "ko" ? row.track_ko : `${row.track_en} (${row.track_ko})`}</strong></td>
                <td>${row.races}</td>
                <td><strong>${row.win_pct}%</strong></td>
                <td>${row.place_pct}%</td>
                <td style="color:${roiColor};font-weight:700">${roiStr}</td>
                <td>${row.brier ?? "-"}</td>
                <td>${row.log_loss}</td>
              </tr>`;
          })
          .join("")
      : `<tr><td colspan="7" class="muted">-</td></tr>`;
  }

  // Staking Strategy ROI & By-Distance / By-Field-Size Breakdown
  const roiGrid = document.getElementById("staking-roi-grid");
  if (roiGrid) {
    const fmtRoi = (v) => (v !== null && v !== undefined ? `${v >= 0 ? "+" : ""}${v}%` : "N/A");
    const colRoi = (v) => (v > 0 ? "#4ade80" : v < 0 ? "#fca5a5" : "var(--muted)");
    roiGrid.innerHTML = `
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? "균등 베팅 ROI (단승 1순위)" : "Flat-Bet ROI (#1 Pick)"}</div>
        <strong style="color:${colRoi(m.flat_bet_roi_pct)};font-size:16px">${fmtRoi(m.flat_bet_roi_pct)}</strong>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? "쿼터 켈리 베팅 ROI" : "Quarter-Kelly Staking ROI"}</div>
        <strong style="color:${colRoi(m.kelly_roi_pct)};font-size:16px">${fmtRoi(m.kelly_roi_pct)}</strong>
      </div>
      <div class="summary-item">
        <div class="kpi-label">${currentLang === "ko" ? `가치 베팅 전용 ROI (EV ≥ 1.10, ${m.value_only_bets || 0}회)` : `Value-Only ROI (EV ≥ 1.10, ${m.value_only_bets || 0} bets)`}</div>
        <strong style="color:${colRoi(m.value_only_roi_pct)};font-size:16px">${fmtRoi(m.value_only_roi_pct)}</strong>
      </div>
    `;
  }
  const bdBody = document.getElementById("by-dist-tbody");
  if (bdBody) {
    const rows = m.by_distance || [];
    bdBody.innerHTML = rows.length
      ? rows
          .map(
            (r) => `<tr>
              <td><strong>${currentLang === "ko" ? r.category_ko : r.category_en}</strong></td>
              <td>${r.races}</td>
              <td><strong>${r.win_pct}%</strong></td>
              <td>${r.place_pct}%</td>
              <td>${r.log_loss}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="muted">-</td></tr>`;
  }
  const bfBody = document.getElementById("by-field-tbody");
  if (bfBody) {
    const rows = m.by_field_size || [];
    bfBody.innerHTML = rows.length
      ? rows
          .map(
            (r) => `<tr>
              <td><strong>${currentLang === "ko" ? r.label_ko : r.label_en}</strong></td>
              <td>${r.races}</td>
              <td><strong>${r.win_pct}%</strong></td>
              <td>${r.place_pct}%</td>
              <td>${r.log_loss}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="muted">-</td></tr>`;
  }

  // Automated Prediction vs Actual Result Grading Log
  const gp = statusData.graded_predictions || { graded_count: 0, rows: [] };
  const gSummary = document.getElementById("grading-summary-text");
  if (gSummary) {
    gSummary.textContent = gp.graded_count > 0
      ? (currentLang === "ko"
          ? `자동 채점 완료 ${gp.graded_count}경주 • 단승 적중 ${gp.win_hit_pct}% • 연승 적중 ${gp.place_hit_pct}%`
          : `Graded ${gp.graded_count} live races • Win Hit ${gp.win_hit_pct}% • Place Hit ${gp.place_hit_pct}%`)
      : (currentLang === "ko"
          ? "실제 경주를 조회하면 자동으로 예측이 기록되며, 경주 종료 후 동기화 시 실제 결과와 자동 채점됩니다."
          : "Live race predictions are logged automatically and graded once finished results are synced.");
  }
  const gBody = document.getElementById("grading-tbody");
  if (gBody) {
    gBody.innerHTML = gp.rows && gp.rows.length
      ? gp.rows
          .map((r) => {
            const stBadge =
              r.status === "win"
                ? `<span class="ev-badge ev-pos">WIN (1착)</span>`
                : r.status === "place"
                  ? `<span class="ev-badge ev-mid">PLACE (${r.pick1_ord}착)</span>`
                  : r.status === "miss"
                    ? `<span class="ev-badge ev-neg">MISS (${r.pick1_ord || "-"}착)</span>`
                    : `<span class="ev-badge ev-neg">${currentLang === "ko" ? "경기 대기" : "Pending"}</span>`;
            return `
              <tr>
                <td>${r.rc_date}</td>
                <td>${r.track_ko} R${r.rc_no}</td>
                <td>${r.pick1}</td>
                <td>${r.actual_winner || "-"}</td>
                <td>${stBadge}</td>
              </tr>`;
          })
          .join("")
      : `<tr><td colspan="5" class="muted">${currentLang === "ko" ? "아직 기록된 실시간 예측이 없습니다." : "No live predictions logged yet."}</td></tr>`;
  }

  document.getElementById("training-summary").innerHTML = `
    <div class="summary-item"><div class="kpi-label">${t("sum_source")}</div><strong>${isReal ? t("sum_source_real") : t("sum_source_demo")}</strong></div>
    <div class="summary-item"><div class="kpi-label">${t("sum_arch")}</div><strong>${s.model_type}</strong></div>
    <div class="summary-item"><div class="kpi-label">${t("sum_races")}</div><strong>${s.total_races} (${s.total_entries})</strong></div>
    <div class="summary-item"><div class="kpi-label">${t("sum_date")}</div><strong>${s.date_range}</strong></div>
    <div class="summary-item"><div class="kpi-label">${t("sum_tracks")}</div><strong>${s.tracks_covered.join(" • ")}</strong></div>
  `;
}

function populateRaceSelect(autoLoad = true) {
  const select = document.getElementById("race-select");
  const prevId = select.value;
  const filtered = currentFilter === "all"
    ? allRaces
    : allRaces.filter((r) => String(r.meet) === String(currentFilter));

  select.innerHTML = filtered
    .map((r) => {
      const label = currentLang === "ko"
        ? `${r.track_ko} ${r.rc_no}경주 • ${r.rc_dist}m (${r.dist_cat_ko || ""}) • ${r.grade} (${r.track_cond})`
        : `${r.track_en} (${r.track_ko}) R${r.rc_no} • ${r.rc_dist}m • ${r.grade} (${r.track_cond})`;
      return `<option value="${r.race_id}">${label}</option>`;
    })
    .join("");

  if (prevId && filtered.some((r) => r.race_id === prevId)) {
    select.value = prevId;
    if (autoLoad) {
      loadRacePrediction(prevId);
    }
  } else if (autoLoad && filtered.length > 0) {
    loadRacePrediction(filtered[0].race_id);
  } else if (filtered.length === 0) {
    const banner = document.getElementById("race-banner");
    if (banner) {
      banner.innerHTML = `
        <div>
          <div class="race-title">${currentLang === "ko" ? "실제 KRA 출주표 및 과거 성적 동기화 중..." : "Syncing Real KRA Racecards & History..."}</div>
          <div class="muted">${currentLang === "ko" ? "데모 데이터를 표시하지 않습니다. 동기화가 완료되면 실제 경주가 자동으로 표시됩니다." : "Demo data is disabled. Real KRA races will appear automatically once sync completes."}</div>
        </div>`;
    }
  }
}

async function loadRacePrediction(raceId) {
  const data = await fetchJSON(`/api/races/${encodeURIComponent(raceId)}/predict`);
  renderPrediction(data);
}

function renderPrediction(data) {
  currentPrediction = data;
  const race = data.race;
  const top = data.top_pick;
  const bestVal = data.value_picks[0];

  currentRacePayload = {
    race_id: race.race_id,
    rc_date: race.rc_date,
    meet: race.meet,
    rc_no: race.rc_no,
    rc_dist: race.rc_dist,
    grade: race.grade,
    weather: race.weather || "맑음",
    track_cond: race.track_cond,
    moisture_pct: race.moisture_pct ?? 7,
    entries: data.predictions.map((p) => ({
      chul_no: p.chul_no,
      hr_no: p.hr_no,
      hr_name: p.hr_name,
      sire_name: p.sire_name === "-" ? "" : p.sire_name,
      running_style: p.running_style,
      ord1c: p.ord1c ?? null,
      ord2c: p.ord2c ?? null,
      ord3c: p.ord3c ?? null,
      ord4c: p.ord4c ?? null,
      last_corners: p.last_corners || "",
      training_score: p.training_score,
      age: p.age,
      sex: p.sex,
      rating: p.rating,
      wg_budam: p.wg_budam,
      wg_hr: p.wg_hr,
      wg_diff: p.wg_diff,
      jk_name: p.jk_name,
      tr_name: p.tr_name,
      win_odds: p.win_odds,
    })),
  };
  renderWhatIfEditor();

  const pace = race.pace_summary || { n_front: 0, n_stalker: 0, n_closer: 0, pace_label: "" };
  const trackCharText = currentLang === "ko"
    ? (TRACK_CHAR_KO[race.meet] || race.track_characteristics)
    : race.track_characteristics;

  const raceHeading = currentLang === "ko"
    ? `${race.track_ko} 경마장 — 제 ${race.rc_no}경주`
    : `${race.track_en} (${race.track_ko}) — Race ${race.rc_no}`;

  const raceSub = currentLang === "ko"
    ? `경주일자: ${race.rc_date} • 출처: ${race.source === "demo" ? "데모" : race.source.toUpperCase()}`
    : `Date: ${race.rc_date} • Source: ${race.source.toUpperCase()}`;

  const weatherIcons = { "맑음": "☀️", "흐림": "☁️", "비": "🌧️", "눈": "❄️" };
  const wIcon = weatherIcons[race.weather] || "🌤️";
  const weatherChip = currentLang === "ko"
    ? `${wIcon} 날씨: ${race.weather}`
    : `${wIcon} Weather: ${race.weather_en} (${race.weather})`;
  const estTag = race.moisture_estimated ? (currentLang === "ko" ? " (기상추정)" : " (live wx est.)") : "";
  const trackChip = currentLang === "ko"
    ? `💧 주로: ${race.track_cond} • 함수율 ${race.moisture_pct}%${estTag}`
    : `💧 Track: ${race.track_cond_en} (${race.track_cond}) • Moisture ${race.moisture_pct}%${estTag}`;

  document.getElementById("race-banner").innerHTML = `
    <div>
      <div class="race-title">${raceHeading}</div>
      <div class="muted">${raceSub}</div>
    </div>
    <div class="race-meta">
      <span class="meta-chip">${race.rc_dist}m • ${race.dist_cat_ko}${currentLang === "en" ? ` (${race.dist_cat_en})` : ""}</span>
      <span class="meta-chip">${race.grade || "Open"}</span>
      <span class="meta-chip">${weatherChip}</span>
      <span class="meta-chip">${trackChip}</span>
      <span class="meta-chip">${race.n_runners} ${t("runners_unit")}</span>
      <span class="meta-chip" style="border-color:#3b82f6;color:#93c5fd">${race.model_used || "KRA Model"}</span>
    </div>
    <div class="track-char-line">
      <span><strong>${currentLang === "ko" ? "주로 특성:" : "Track Characteristics:"}</strong> ${trackCharText}</span>
      <span><strong>${currentLang === "ko" ? "전개 분석:" : "Pace Analysis:"}</strong> ${pace.pace_label} (선행 ${pace.n_front} • 선입 ${pace.n_stalker} • 추입 ${pace.n_closer})</span>
    </div>
  `;

  // Data Completeness / Low-Confidence Gate Banner
  const confEl = document.getElementById("confidence-banner");
  if (confEl) {
    if (race.confidence_level === "low") {
      confEl.innerHTML = currentLang === "ko"
        ? `<div><strong>⚠️ 예측 신뢰도 낮음 (데이터 충족률 ${race.completeness_pct}%):</strong> 신마 비중이 높거나 과거 성적이 아직 동기화되지 않았습니다. 보수적 EV 기준(≥ ${race.ev_threshold})이 자동 적용됩니다.</div>`
        : `<div><strong>⚠️ Low Prediction Confidence (Data Completeness ${race.completeness_pct}%):</strong> Mostly debut runners or history sync incomplete. Conservative EV threshold (≥ ${race.ev_threshold}) applied automatically.</div>`;
      confEl.classList.remove("hidden");
    } else {
      confEl.classList.add("hidden");
    }
  }

  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_win_pick")}</div>
      <div class="kpi-value" style="color:#4ade80">#${top.chul_no} ${top.hr_name}</div>
      <div class="kpi-sub">${currentLang === "ko" ? `단승 ${top.win_pct}% • 연승 ${top.top3_pct}% • 적정 ${top.fair_odds}배` : `Win ${top.win_pct}% • Top-3 ${top.top3_pct}% • Fair ${top.fair_odds}x`}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_val_pick")}</div>
      <div class="kpi-value" style="color:#fbbf24">${bestVal ? `#${bestVal.chul_no} ${bestVal.hr_name}` : t("kpi_no_edge")}</div>
      <div class="kpi-sub">${bestVal ? `EV ${bestVal.ev} • ${t("mkt_label")} ${bestVal.win_odds}x • Kelly ${bestVal.kelly_pct}%` : t("kpi_no_edge_sub")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_quinella")}</div>
      <div class="kpi-value" style="color:#60a5fa">${data.exotics.quinella[0]?.combo || "-"}</div>
      <div class="kpi-sub">${data.exotics.quinella[0]?.horses || ""} (${data.exotics.quinella[0]?.prob || 0}%)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">${t("kpi_trifecta")}</div>
      <div class="kpi-value">${data.exotics.trifecta[0]?.combo || "-"}</div>
      <div class="kpi-sub">${t("est_hit")}: ${data.exotics.trifecta[0]?.prob || 0}%</div>
    </div>
  `;

  const tbody = document.getElementById("pred-tbody");
  tbody.innerHTML = data.predictions
    .map((p) => {
      let evHtml = `<span class="ev-badge ev-neg">N/A</span>`;
      if (p.ev !== null) {
        const cls = p.is_value ? "ev-pos" : p.ev >= 0.95 ? "ev-mid" : "ev-neg";
        const edgeSign = p.edge_pct >= 0 ? "+" : "";
        evHtml = `<span class="ev-badge ${cls}">EV ${p.ev.toFixed(2)} (${edgeSign}${p.edge_pct}%)</span>`;
      }
      const factorsHtml = p.factors
        .map((f) => `<span class="factor-chip">${translateFactor(f)}</span>`)
        .join("");
      const styleCls = p.running_style === "선행"
        ? "style-front"
        : p.running_style === "추입"
          ? "style-closer"
          : p.running_style === "신마"
            ? "ev-neg"
            : "style-stalker";
      const layoffHtml = p.is_layoff_horse
        ? `<span class="layoff-badge">휴양마 ${p.days_since_last_race}${currentLang === "ko" ? "일" : "d"}</span>`
        : "";
      const ageStr = currentLang === "ko" ? `${p.age}세` : `${p.age}y`;
      const careerStr = p.hr_starts > 0
        ? (currentLang === "ko" ? ` • 통산 ${p.hr_starts}전 ${p.hr_wins ?? 0}승` : ` • ${p.hr_starts}st ${p.hr_wins ?? 0}W`)
        : "";
      const secParts = [];
      if (p.avg_s1f) secParts.push(`S1F ${p.avg_s1f}`);
      if (p.avg_g3f) secParts.push(`G3F ${p.avg_g3f}`);
      if (p.avg_g1f) secParts.push(`G1F ${p.avg_g1f}`);
      let secLine1 = secParts.length ? secParts.join(" · ") : (p.avg_speed_mps ? `${p.avg_speed_mps} m/s` : "");
      if (!secLine1) {
        if (p.recent_finishes) {
          secLine1 = currentLang === "ko" ? `최근 착순: ${p.recent_finishes}` : `Recent: ${p.recent_finishes}`;
        } else if (p.hr_starts > 0) {
          secLine1 = currentLang === "ko"
            ? `통산 ${p.hr_starts}전 ${p.hr_wins ?? 0}승 (연승 ${p.hr_top3_rate}%)`
            : `${p.hr_starts}st ${p.hr_wins ?? 0}W (Top3 ${p.hr_top3_rate}%)`;
        } else {
          secLine1 = currentLang === "ko" ? "신마 (첫 출주)" : "Debut Runner";
        }
      }
      const timeLabel = currentLang === "ko" ? "기록" : "Time";
      const secParts2 = [];
      if (p.last_corners) {
        const cTag = p.corners_estimated ? (currentLang === "ko" ? " (전개예상)" : " (proj.)") : "";
        secParts2.push(`1C-4C: ${p.last_corners}${cTag}`);
      }
      if (p.final_time) secParts2.push(`${timeLabel} ${p.final_time}`);
      if (p.recent_finishes && secParts.length) {
        secParts2.push(currentLang === "ko" ? `최근 ${p.recent_finishes}` : `Last ${p.recent_finishes}`);
      }
      const secLine2 = secParts2.length
        ? secParts2.join(" · ")
        : (p.hr_starts > 0 || p.recent_finishes
            ? (currentLang === "ko" ? "구간·코너 API 미제공 (최근성적 반영)" : "Sectionals N/A in API (form active)")
            : (currentLang === "ko" ? "과거 출주 기록 없음" : "No prior starts"));
      return `
        <tr class="${p.pred_rank === 1 ? "top-pick-row" : ""}">
          <td><span class="rank-badge ${p.pred_rank === 1 ? "rank-1" : ""}">#${p.pred_rank}</span></td>
          <td><span class="gate-badge">${p.chul_no}</span></td>
          <td>
            <strong>${p.hr_name}</strong>${layoffHtml}
            <div class="muted" style="font-size:11px">부마: ${p.sire_name} • ${ageStr} ${p.sex} • ${p.wg_hr}kg (${p.wg_diff >= 0 ? "+" : ""}${p.wg_diff})${careerStr}</div>
          </td>
          <td><span class="style-badge ${styleCls}">${p.running_style}</span></td>
          <td>
            <div style="font-size:12px;font-weight:600">${secLine1}</div>
            <div class="muted" style="font-size:11px">${secLine2}</div>
          </td>
          <td><strong>${p.training_score}</strong></td>
          <td>
            <div>${p.jk_name} <span class="muted">(${p.jk_win_rate}%)</span></div>
            <div class="muted" style="font-size:11px">${p.tr_name} (${p.tr_win_rate}%)</div>
          </td>
          <td>${p.rating}</td>
          <td>${p.wg_budam}kg</td>
          <td class="bar-cell">
            <strong>${p.win_pct}%</strong>
            <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(p.win_pct * 2.2, 100)}%"></div></div>
          </td>
          <td class="bar-cell">
            <strong>${p.top3_pct}%</strong>
            <div class="bar-bg"><div class="bar-fill green" style="width:${Math.min(p.top3_pct, 100)}%"></div></div>
          </td>
          <td>
            <div>${t("fair_label")} <strong>${p.fair_odds}x</strong></div>
            <div class="muted" style="font-size:11px">${t("mkt_label")} ${p.win_odds ? `${p.win_odds}x` : "-"}</div>
          </td>
          <td>${evHtml}</td>
          <td>${factorsHtml}</td>
        </tr>
      `;
    })
    .join("");

  const renderExotic = (elId, items) => {
    document.getElementById(elId).innerHTML = items
      .map(
        (it) => {
          const reason = currentLang === "ko" ? it.reason_ko : it.reason_en;
          const reasonHtml = reason
            ? `<div class="exotic-reason">${reason}</div>`
            : "";
          return `
        <div class="exotic-item">
          <div style="flex:1;padding-right:10px">
            <div class="exotic-combo">${it.combo}</div>
            <div class="exotic-horses">${it.horses}</div>
            ${reasonHtml}
          </div>
          <div class="exotic-prob">
            <div>${it.prob}%</div>
            <div class="muted" style="font-size:11px">${t("fair_label")} ${it.fair_odds}x</div>
          </div>
        </div>`;
        }
      )
      .join("");
  };
  renderExotic("exotic-quinella", data.exotics.quinella);
  renderExotic("exotic-exacta", data.exotics.exacta);
  renderExotic("exotic-trifecta", data.exotics.trifecta);
  if (document.getElementById("exotic-exact-trifecta") && data.exotics.exact_trifecta) {
    renderExotic("exotic-exact-trifecta", data.exotics.exact_trifecta);
  }
  renderBankerSection(data.predictions);
  renderDarkHorses(data.dark_horses || []);
}

function computeBankerTicketsClient(predictions, anchorNo) {
  if (!predictions || !predictions.length) return null;
  const ordered = [...predictions].sort((a, b) => b.win_prob - a.win_prob);
  const anchor = ordered.find((r) => r.chul_no === Number(anchorNo)) || ordered[0];
  const others = ordered.filter((r) => r.chul_no !== anchor.chul_no);
  const pa = anchor.win_prob;
  const da = Math.max(1.0 - pa, 1e-6);

  const qList = others.slice(0, 5).map((b) => {
    const pb = b.win_prob;
    const db = Math.max(1.0 - pb, 1e-6);
    const p = pa * (pb / da) + pb * (pa / db);
    return {
      combo: `${anchor.chul_no} - ${b.chul_no}`,
      horses: `${anchor.hr_name} / ${b.hr_name}`,
      prob: Math.round(p * 1000) / 10,
      fair_odds: Math.round((1.0 / Math.max(p, 1e-4)) * 10) / 10,
    };
  }).sort((a, b) => b.prob - a.prob).slice(0, 3);

  const trioList = [];
  const exactTriList = [];
  const pool = others.slice(0, 5);
  for (let i = 0; i < pool.length; i++) {
    const b = pool[i];
    const pb = b.win_prob;
    for (let j = i + 1; j < pool.length; j++) {
      const c = pool[j];
      const pc = c.win_prob;
      const perms = [
        [pa, pb, pc], [pa, pc, pb],
        [pb, pa, pc], [pb, pc, pa],
        [pc, pa, pb], [pc, pb, pa],
      ];
      let pTrio = 0;
      for (const [x, y, z] of perms) {
        pTrio += x * (y / Math.max(1 - x, 1e-6)) * (z / Math.max(1 - x - y, 1e-6));
      }
      trioList.push({
        combo: `${anchor.chul_no} - ${b.chul_no} - ${c.chul_no}`,
        horses: `${anchor.hr_name} / ${b.hr_name} / ${c.hr_name}`,
        prob: Math.round(pTrio * 1000) / 10,
        fair_odds: Math.round((1.0 / Math.max(pTrio, 1e-4)) * 10) / 10,
      });
      const pAbc = pa * (pb / da) * (pc / Math.max(1 - pa - pb, 1e-6));
      const pAcb = pa * (pc / da) * (pb / Math.max(1 - pa - pc, 1e-6));
      exactTriList.push({
        combo: `${anchor.chul_no} → ${b.chul_no} → ${c.chul_no}`,
        horses: `${anchor.hr_name} → ${b.hr_name} → ${c.hr_name}`,
        prob: Math.round(pAbc * 1000) / 10,
        fair_odds: Math.round((1.0 / Math.max(pAbc, 1e-4)) * 10) / 10,
      });
      exactTriList.push({
        combo: `${anchor.chul_no} → ${c.chul_no} → ${b.chul_no}`,
        horses: `${anchor.hr_name} → ${c.hr_name} → ${b.hr_name}`,
        prob: Math.round(pAcb * 1000) / 10,
        fair_odds: Math.round((1.0 / Math.max(pAcb, 1e-4)) * 10) / 10,
      });
    }
  }
  trioList.sort((a, b) => b.prob - a.prob);
  exactTriList.sort((a, b) => b.prob - a.prob);

  return {
    anchor,
    quinella_3: qList,
    trio_3: trioList.slice(0, 3),
    exact_trifecta_3: exactTriList.slice(0, 3),
  };
}

function renderBankerSection(predictions, forcedAnchorNo = null) {
  const sel = document.getElementById("banker-select");
  const grid = document.getElementById("banker-grid");
  if (!sel || !grid || !predictions || !predictions.length) return;

  const anchorNo = forcedAnchorNo ?? predictions[0].chul_no;
  sel.innerHTML = predictions
    .map((p) => `<option value="${p.chul_no}" ${p.chul_no === Number(anchorNo) ? "selected" : ""}>#${p.chul_no} ${p.hr_name} (${p.win_pct}%)</option>`)
    .join("");
  sel.onchange = () => renderBankerSection(predictions, Number(sel.value));

  const bt = computeBankerTicketsClient(predictions, anchorNo);
  if (!bt) return;
  const a = bt.anchor;
  const renderRows = (items) =>
    items
      .map(
        (it) => `
      <div class="banker-row">
        <div>
          <div class="banker-combo">${it.combo}</div>
          <div class="banker-horses">${it.horses}</div>
        </div>
        <div class="banker-prob">${it.prob}% <span class="muted" style="font-size:10px">(${it.fair_odds}x)</span></div>
      </div>`
      )
      .join("");

  const isKo = currentLang === "ko";
  grid.innerHTML = `
    <div class="banker-box">
      <div class="banker-box-title">
        <span>${isKo ? "단승 (1착 적중)" : "Win (단승)"}</span>
        <span class="ko-tag">${isKo ? "축마 1두" : "Anchor"}</span>
      </div>
      <div class="banker-row">
        <div>
          <div class="banker-combo">#${a.chul_no} ${a.hr_name}</div>
          <div class="banker-horses">${isKo ? `연승 ${a.top3_pct}% • ${a.jk_name}` : `Top-3 ${a.top3_pct}% • ${a.jk_name}`}</div>
        </div>
        <div class="banker-prob">${a.win_pct}% <span class="muted" style="font-size:10px">(${a.fair_odds}x)</span></div>
      </div>
    </div>
    <div class="banker-box">
      <div class="banker-box-title">
        <span>${isKo ? "복승 3방 (1·2착 무순)" : "Quinella 3-Way (복승 3방)"}</span>
        <span class="ko-tag">3 조합</span>
      </div>
      ${renderRows(bt.quinella_3)}
    </div>
    <div class="banker-box">
      <div class="banker-box-title">
        <span>${isKo ? "삼복승 3방 (1·2·3착 무순)" : "Trio 3-Way (삼복승 3방)"}</span>
        <span class="ko-tag">3 조합</span>
      </div>
      ${renderRows(bt.trio_3)}
    </div>
    <div class="banker-box">
      <div class="banker-box-title">
        <span>${isKo ? "삼쌍승 3방 (축마 1착 고정)" : "Exact Trifecta 3-Way (삼쌍승 3방)"}</span>
        <span class="ko-tag">1→2→3</span>
      </div>
      ${renderRows(bt.exact_trifecta_3)}
    </div>
  `;
}

function renderDarkHorses(darkHorses) {
  const el = document.getElementById("dark-horse-list");
  if (!el) return;
  const isKo = currentLang === "ko";
  if (!darkHorses || !darkHorses.length) {
    el.innerHTML = `<div class="muted">${isKo ? "이번 경주에서는 뚜렷한 복병마 후보가 감지되지 않았습니다." : "No standout dark horse upset candidates detected in this race."}</div>`;
    return;
  }
  el.innerHTML = darkHorses
    .map((dh) => {
      const sigs = (isKo ? dh.signals_ko : dh.signals_en) || [];
      const oddsTxt = dh.win_odds
        ? (isKo ? `현재 ${dh.win_odds}배 (적정 ${dh.fair_odds}배)` : `Mkt ${dh.win_odds}x (Fair ${dh.fair_odds}x)`)
        : (isKo ? `예상 적정 배당 ${dh.fair_odds}배` : `Est. Fair Odds ${dh.fair_odds}x`);
      return `
        <div class="dark-horse-item">
          <div class="dh-top">
            <div class="dh-name">#${dh.chul_no} ${dh.hr_name}</div>
            <span class="ev-badge ev-mid">${isKo ? `모델 ${dh.pred_rank}순위 • 연승 ${dh.top3_pct}%` : `Rank #${dh.pred_rank} • Top-3 ${dh.top3_pct}%`}</span>
          </div>
          <div class="dh-meta">
            ${dh.running_style} (${dh.running_style_en}) • ${dh.jk_name} • ${isKo ? `단승 ${dh.win_pct}%` : `Win ${dh.win_pct}%`} • <strong>${oddsTxt}</strong>
          </div>
          <ul class="dh-reasons">
            ${sigs.map((s) => `<li>${s}</li>`).join("")}
          </ul>
        </div>
      `;
    })
    .join("");
}

function renderWhatIfEditor() {
  if (!currentRacePayload) return;
  const meetSel = document.getElementById("wi-meet");
  const distInp = document.getElementById("wi-dist");
  const gradeInp = document.getElementById("wi-grade");
  const wSel = document.getElementById("wi-weather");
  const cSel = document.getElementById("wi-cond");
  const mInp = document.getElementById("wi-moisture");
  if (meetSel) meetSel.value = String(currentRacePayload.meet || 1);
  if (distInp) distInp.value = currentRacePayload.rc_dist || 1200;
  if (gradeInp) {
    const gVal = currentRacePayload.grade || "국4등급";
    if (!Array.from(gradeInp.options).some((o) => o.value === gVal)) {
      const opt = document.createElement("option");
      opt.value = gVal;
      opt.textContent = gVal;
      gradeInp.appendChild(opt);
    }
    gradeInp.value = gVal;
  }
  if (wSel) wSel.value = currentRacePayload.weather || "맑음";
  if (cSel) cSel.value = currentRacePayload.track_cond || "양호";
  if (mInp) {
    const mVal = String(currentRacePayload.moisture_pct ?? 7);
    if (!Array.from(mInp.options).some((o) => o.value === mVal)) {
      const opt = document.createElement("option");
      opt.value = mVal;
      opt.textContent = `${mVal}%`;
      mInp.appendChild(opt);
    }
    mInp.value = mVal;
  }

  const sorted = [...currentRacePayload.entries].sort((a, b) => a.chul_no - b.chul_no);
  const h = t("wi_headers");
  const header = `
    <div class="whatif-header">
      <div>${h[0]}</div><div>${h[1]}</div><div>${h[2]}</div><div>${h[3]}</div><div>${h[4]}</div><div>${h[5]}</div>
    </div>`;
  const rows = sorted
    .map((r, idx) => {
      const parts = String(r.last_corners || "").split("-").map((x) => (x && x !== "-" ? x : ""));
      const c1 = r.ord1c ?? parts[0] ?? "";
      const c2 = r.ord2c ?? parts[1] ?? "";
      const c3 = r.ord3c ?? parts[2] ?? "";
      const c4 = r.ord4c ?? parts[3] ?? "";
      return `
      <div class="whatif-row" data-idx="${idx}">
        <span class="gate-badge">${r.chul_no}</span>
        <div class="wi-horse-col">
          <strong>${r.hr_name}</strong>
          <div class="muted" style="font-size:11px">${r.jk_name}</div>
        </div>
        <div class="wi-corners">
          <div class="wi-corner-cell"><span>1C</span><input type="number" min="1" max="18" class="wi-c1" value="${c1}" placeholder="-" /></div>
          <span class="wi-arrow">→</span>
          <div class="wi-corner-cell"><span>2C</span><input type="number" min="1" max="18" class="wi-c2" value="${c2}" placeholder="-" /></div>
          <span class="wi-arrow">→</span>
          <div class="wi-corner-cell"><span>3C</span><input type="number" min="1" max="18" class="wi-c3" value="${c3}" placeholder="-" /></div>
          <span class="wi-arrow">→</span>
          <div class="wi-corner-cell"><span>4C</span><input type="number" min="1" max="18" class="wi-c4" value="${c4}" placeholder="-" /></div>
        </div>
        <div class="wi-field-mini">
          <span class="mini-lbl">${h[3]}</span>
          <input type="number" class="wi-rating" value="${r.rating}" />
        </div>
        <div class="wi-field-mini">
          <span class="mini-lbl">${h[4]}</span>
          <input type="number" step="0.5" class="wi-budam" value="${r.wg_budam}" />
        </div>
        <div class="wi-odds-col">
          <span class="mini-lbl odds-lbl">${currentLang === "ko" ? "단승 배당 (배)" : "Win Odds (x)"}</span>
          <div class="odds-stepper">
            <button type="button" class="odds-step-btn wi-odds-dec" title="-">−</button>
            <input type="number" step="0.1" min="1.1" class="wi-odds" value="${r.win_odds ?? ""}" placeholder="${currentLang === "ko" ? "배당 입력" : "Odds"}" />
            <button type="button" class="odds-step-btn wi-odds-inc" title="+">+</button>
          </div>
        </div>
      </div>`;
    })
    .join("");
  const container = document.getElementById("whatif-container");
  container.innerHTML = header + rows;
  container.querySelectorAll(".odds-stepper").forEach((wrap) => {
    const inp = wrap.querySelector(".wi-odds");
    wrap.querySelector(".wi-odds-dec").addEventListener("click", () => {
      const cur = Number(inp.value);
      if (!inp.value || Number.isNaN(cur)) {
        inp.value = "2.0";
        return;
      }
      const step = cur > 5.0 ? 0.5 : 0.2;
      inp.value = Math.max(1.1, Math.round((cur - step) * 10) / 10).toFixed(1);
    });
    wrap.querySelector(".wi-odds-inc").addEventListener("click", () => {
      const cur = Number(inp.value);
      if (!inp.value || Number.isNaN(cur)) {
        inp.value = "2.0";
        return;
      }
      const step = cur >= 5.0 ? 0.5 : 0.2;
      inp.value = Math.min(99.9, Math.round((cur + step) * 10) / 10).toFixed(1);
    });
  });
}

async function refreshAll() {
  const [statusData, racesData] = await Promise.all([
    fetchJSON("/api/status"),
    fetchJSON("/api/races"),
  ]);
  renderStatus(statusData);
  allRaces = racesData.races;
  populateRaceSelect(true);

  if (statusData.syncing) {
    setTimeout(() => {
      refreshAll().catch(() => {});
    }, 5000);
  }
}

async function init() {
  document.getElementById("btn-lang-toggle").addEventListener("click", () => {
    currentLang = currentLang === "en" ? "ko" : "en";
    localStorage.setItem("kra_lang", currentLang);
    applyStaticTranslations();
  });

  document.querySelectorAll(".tab").forEach((btn) =>
    btn.addEventListener("click", () => switchTab(btn.dataset.tab))
  );

  document.getElementById("btn-go-kra").addEventListener("click", () => switchTab("kra-api"));
  document.getElementById("btn-edit-race").addEventListener("click", () => switchTab("upload"));
  document.getElementById("btn-compact-view").addEventListener("click", () => {
    compactMode = !compactMode;
    document.getElementById("pred-table").classList.toggle("compact-mode", compactMode);
    document.getElementById("btn-compact-view").textContent = compactMode ? t("btn_compact_off") : t("btn_compact");
  });

  const morningBtn = document.getElementById("btn-morning-refresh");
  if (morningBtn) {
    morningBtn.addEventListener("click", async () => {
      hideMsg("sync-msg");
      morningBtn.disabled = true;
      try {
        const res = await fetchJSON("/api/kra/refresh-morning", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ service_key: document.getElementById("kra-key").value.trim() }),
        });
        showMsg(
          "sync-msg",
          res.using_cached
            ? (currentLang === "ko" ? "⚠️ KRA 응답 지연 — 기존 정상 캐시 경주표를 유지합니다." : res.message)
            : (currentLang === "ko"
                ? `당일 경주표 ${res.count}건(${res.rc_date}) 새로고침 완료!`
                : `Refreshed ${res.count} racecards for ${res.rc_date}!`),
          !res.using_cached
        );
        await refreshAll();
      } catch (err) {
        showMsg("sync-msg", err.message);
      } finally {
        morningBtn.disabled = false;
      }
    });
  }

  document.querySelectorAll("#track-filter .pill").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll("#track-filter .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentFilter = btn.dataset.meet;
      populateRaceSelect(true);
    })
  );

  document.getElementById("race-select").addEventListener("change", (e) => {
    loadRacePrediction(e.target.value);
  });

  document.getElementById("sched-date-preset").addEventListener("change", (e) => {
    document.getElementById("sched-date").value = e.target.value;
  });

  document.getElementById("btn-save-key").addEventListener("click", async () => {
    hideMsg("key-msg");
    const key = document.getElementById("kra-key").value.trim();
    try {
      await fetchJSON("/api/config/key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ service_key: key }),
      });
      showMsg(
        "key-msg",
        currentLang === "ko"
          ? "인증키가 로컬에 저장되었습니다. 이제 연결 테스트 또는 데이터 동기화를 진행하세요."
          : "API key saved locally! You can now test or sync real KRA data.",
        true
      );
      const statusData = await fetchJSON("/api/status");
      renderStatus(statusData);
    } catch (err) {
      showMsg("key-msg", err.message);
    }
  });

  document.getElementById("btn-test-key").addEventListener("click", async () => {
    hideMsg("key-msg");
    const key = document.getElementById("kra-key").value.trim();
    try {
      const res = await fetchJSON("/api/kra/test-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ service_key: key }),
      });
      showMsg(
        "key-msg",
        currentLang === "ko"
          ? `연결 성공! KRA API에서 총 ${res.total_records_available.toLocaleString()}건의 과거 성적 데이터가 확인되었습니다.`
          : `Connection OK! KRA API returned ${res.total_records_available.toLocaleString()} historical records available.`,
        true
      );
      const statusData = await fetchJSON("/api/status");
      renderStatus(statusData);
    } catch (err) {
      showMsg("key-msg", err.message);
    }
  });

  document.getElementById("chk-auto-sync").addEventListener("change", async (e) => {
    try {
      await fetchJSON("/api/config/auto-sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: e.target.checked }),
      });
      showMsg(
        "sync-msg",
        e.target.checked
          ? (currentLang === "ko"
              ? "자동 동기화가 켜졌습니다. 30분마다 종료된 경주를 확인해 자동 재학습합니다."
              : "Auto-Sync enabled: checking every 30 min for newly finished races and retraining automatically.")
          : (currentLang === "ko" ? "자동 동기화가 해제되었습니다." : "Auto-Sync disabled."),
        true
      );
    } catch (err) {
      showMsg("sync-msg", err.message);
    }
  });

  document.querySelectorAll(".btn-sync").forEach((btn) =>
    btn.addEventListener("click", async () => {
      hideMsg("sync-msg");
      const days = Number(btn.dataset.days);
      const origText = btn.textContent;
      btn.disabled = true;
      btn.textContent = currentLang === "ko" ? "동기화 중..." : "Syncing KRA...";
      let totalRaces = 0;
      let totalRows = 0;
      let batch = 0;
      const maxBatches = days >= 1000 ? 5 : days >= 300 ? 3 : 1;
      try {
        while (batch < maxBatches) {
          batch += 1;
          const isFinalBatch = batch === maxBatches;
          if (maxBatches > 1) {
            btn.textContent = currentLang === "ko"
              ? `동기화 중 (${batch}/${maxBatches})...`
              : `Syncing (${batch}/${maxBatches})...`;
            showMsg(
              "sync-msg",
              currentLang === "ko"
                ? `배치 ${batch}/${maxBatches} 동기화 중... (현재까지 +${totalRaces}경주 저장됨)`
                : `Running batch ${batch}/${maxBatches}... (+${totalRaces} races saved so far)`,
              true
            );
          }
          const res = await fetchJSON("/api/kra/sync-and-retrain", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              service_key: document.getElementById("kra-key").value.trim(),
              days_back: days,
              max_calls: 220,
              retrain: isFinalBatch,
            }),
          });
          totalRaces += res.races_synced || 0;
          totalRows += res.rows_synced || 0;
          if (!res.remaining_pairs || res.remaining_pairs <= 0 || res.races_synced === 0) {
            if (!res.retrained_on_real_data && totalRaces > 0) {
              await fetchJSON("/api/retrain", { method: "POST" });
            }
            break;
          }
        }
        showMsg(
          "sync-msg",
          currentLang === "ko"
            ? `실제 경주 총 +${totalRaces}건(${totalRows}두) 동기화 및 모델 재학습 완료!`
            : `Synced +${totalRaces} real races (${totalRows} runners) and retrained the ML ensemble!`,
          true
        );
        await refreshAll();
      } catch (err) {
        if (totalRaces > 0) {
          try {
            await fetchJSON("/api/retrain", { method: "POST" });
            await refreshAll();
          } catch (_) {}
          showMsg(
            "sync-msg",
            currentLang === "ko"
              ? `일부 동기화 완료 (+${totalRaces}경주 저장 및 재학습됨). 중단 사유: ${err.message} (내일 이어서 누르면 누적됩니다)`
              : `Saved +${totalRaces} races & retrained before stopping: ${err.message} (click again tomorrow to continue incrementally)`,
            true
          );
        } else {
          showMsg("sync-msg", err.message);
        }
      } finally {
        btn.disabled = false;
        btn.textContent = origText;
      }
    })
  );

  document.getElementById("kra-schedule-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideMsg("sched-msg");
    const meetVal = document.getElementById("sched-meet").value;
    try {
      const res = await fetchJSON("/api/kra/load-schedule", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          service_key: document.getElementById("kra-key").value.trim(),
          rc_date: document.getElementById("sched-date").value.trim(),
          meet: meetVal ? Number(meetVal) : null,
        }),
      });
      allRaces = res.races;
      currentFilter = "all";
      document.querySelectorAll("#track-filter .pill").forEach((b) => b.classList.toggle("active", b.dataset.meet === "all"));
      populateRaceSelect(true);
      showMsg(
        "sched-msg",
        currentLang === "ko"
          ? `실제 경주 ${res.count}건을 불러왔습니다! 예측 화면으로 이동합니다.`
          : `Loaded ${res.count} real KRA races! Switching to predictions...`,
        true
      );
      const statusData = await fetchJSON("/api/status");
      renderStatus(statusData);
      switchTab("predictions");
    } catch (err) {
      showMsg("sched-msg", err.message);
    }
  });

  document.getElementById("kra-fetch-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideMsg("kra-fetch-msg");
    try {
      const payload = {
        service_key: document.getElementById("kra-key").value.trim(),
        meet: Number(document.getElementById("kra-meet").value),
        rc_date: document.getElementById("kra-date").value.trim(),
        rc_no: Number(document.getElementById("kra-rcno").value),
      };
      const data = await fetchJSON("/api/kra/fetch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderPrediction(data);
      switchTab("predictions");
    } catch (err) {
      showMsg("kra-fetch-msg", err.message);
    }
  });

  const histForm = document.getElementById("history-csv-form");
  if (histForm) {
    histForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      hideMsg("history-csv-msg");
      const fileInput = document.getElementById("history-csv-file");
      if (!fileInput.files.length) return;
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      try {
        const res = await fetchJSON("/api/history/upload-csv", { method: "POST", body: fd });
        showMsg(
          "history-csv-msg",
          currentLang === "ko"
            ? `과거 성적 ${res.races_saved}개 경주(${res.rows_saved}두)를 저장했습니다. ${res.retrained_on_real_data ? "실제 데이터로 재학습 완료!" : ""}`
            : `Imported ${res.races_saved} real historical races (${res.rows_saved} runners). ${res.retrained_on_real_data ? "Model retrained on real data!" : ""}`,
          true
        );
        await refreshAll();
      } catch (err) {
        showMsg("history-csv-msg", err.message);
      }
    });
  }

  document.getElementById("btn-retrain").addEventListener("click", async () => {
    const btn = document.getElementById("btn-retrain");
    btn.disabled = true;
    btn.textContent = t("btn_retraining");
    try {
      await fetchJSON("/api/retrain", { method: "POST" });
      await refreshAll();
    } catch (err) {
      alert("Retrain failed: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = t("btn_retrain");
    }
  });

  const csvForm = document.getElementById("csv-upload-form");
  if (csvForm) {
    csvForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      hideMsg("csv-msg");
      const fileInput = document.getElementById("csv-file");
      if (!fileInput.files.length) return;
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("meet", document.getElementById("csv-meet").value);
      fd.append("rc_dist", document.getElementById("csv-dist").value);
      fd.append("track_cond", document.getElementById("csv-cond").value);
      fd.append("grade", document.getElementById("csv-grade").value);
      try {
        const data = await fetchJSON("/api/upload-csv", { method: "POST", body: fd });
        renderPrediction(data);
        switchTab("predictions");
      } catch (err) {
        showMsg("csv-msg", err.message);
      }
    });
  }

  document.getElementById("quick-odds-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentRacePayload) return;
    const raw = document.getElementById("quick-odds-input").value.trim();
    if (!raw) return;
    const tokens = raw.split(/[\s,;/]+/).map((s) => Number(s)).filter((n) => !Number.isNaN(n) && n > 1.0);
    if (tokens.length < 2) {
      alert(currentLang === "ko" ? "최소 2개 이상의 배당률(1.0 초과)을 입력하세요." : "Please enter at least 2 valid odds (> 1.0).");
      return;
    }
    const sorted = [...currentRacePayload.entries].sort((a, b) => a.chul_no - b.chul_no);
    sorted.forEach((entry, idx) => {
      entry.win_odds = idx < tokens.length ? tokens[idx] : null;
    });
    const payload = {
      ...currentRacePayload,
      meet: Number(document.getElementById("wi-meet")?.value) || currentRacePayload.meet,
      rc_dist: Number(document.getElementById("wi-dist")?.value) || currentRacePayload.rc_dist,
      grade: document.getElementById("wi-grade")?.value.trim() || currentRacePayload.grade,
      weather: document.getElementById("wi-weather")?.value || currentRacePayload.weather,
      track_cond: document.getElementById("wi-cond")?.value || currentRacePayload.track_cond,
      moisture_pct: Number(document.getElementById("wi-moisture")?.value) || currentRacePayload.moisture_pct,
      entries: sorted,
    };
    const data = await fetchJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderPrediction(data);
  });

  document.getElementById("btn-clear-odds").addEventListener("click", async () => {
    document.getElementById("quick-odds-input").value = "";
    if (!currentRacePayload) return;
    const sorted = [...currentRacePayload.entries].sort((a, b) => a.chul_no - b.chul_no);
    sorted.forEach((entry) => {
      entry.win_odds = null;
    });
    const payload = {
      ...currentRacePayload,
      meet: Number(document.getElementById("wi-meet")?.value) || currentRacePayload.meet,
      rc_dist: Number(document.getElementById("wi-dist")?.value) || currentRacePayload.rc_dist,
      grade: document.getElementById("wi-grade")?.value.trim() || currentRacePayload.grade,
      weather: document.getElementById("wi-weather")?.value || currentRacePayload.weather,
      track_cond: document.getElementById("wi-cond")?.value || currentRacePayload.track_cond,
      moisture_pct: Number(document.getElementById("wi-moisture")?.value) || currentRacePayload.moisture_pct,
      entries: sorted,
    };
    const data = await fetchJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderPrediction(data);
  });

  document.getElementById("btn-run-whatif").addEventListener("click", async () => {
    if (!currentRacePayload) return;
    const sorted = [...currentRacePayload.entries].sort((a, b) => a.chul_no - b.chul_no);
    const rows = document.querySelectorAll("#whatif-container .whatif-row[data-idx]");
    rows.forEach((rowEl) => {
      const idx = Number(rowEl.dataset.idx);
      sorted[idx].rating = Number(rowEl.querySelector(".wi-rating").value) || sorted[idx].rating;
      sorted[idx].wg_budam = Number(rowEl.querySelector(".wi-budam").value) || sorted[idx].wg_budam;
      const oddsStr = rowEl.querySelector(".wi-odds").value.trim();
      sorted[idx].win_odds = oddsStr ? Number(oddsStr) : null;
      const parseC = (sel) => {
        const v = rowEl.querySelector(sel)?.value.trim();
        return v ? Number(v) : null;
      };
      sorted[idx].ord1c = parseC(".wi-c1");
      sorted[idx].ord2c = parseC(".wi-c2");
      sorted[idx].ord3c = parseC(".wi-c3");
      sorted[idx].ord4c = parseC(".wi-c4");
    });
    const payload = {
      ...currentRacePayload,
      meet: Number(document.getElementById("wi-meet")?.value) || currentRacePayload.meet,
      rc_dist: Number(document.getElementById("wi-dist")?.value) || currentRacePayload.rc_dist,
      grade: document.getElementById("wi-grade")?.value.trim() || currentRacePayload.grade,
      weather: document.getElementById("wi-weather")?.value || currentRacePayload.weather,
      track_cond: document.getElementById("wi-cond")?.value || currentRacePayload.track_cond,
      moisture_pct: Number(document.getElementById("wi-moisture")?.value) || currentRacePayload.moisture_pct,
      entries: sorted,
    };
    const data = await fetchJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderPrediction(data);
    switchTab("predictions");
  });

  applyStaticTranslations();
  await refreshAll();
}

init().catch((err) => {
  console.error(err);
  document.getElementById("model-status-pill").textContent = "Error: " + err.message;
});
