# -*- coding: utf-8 -*-
"""FastAPI 后端入口：双端架构 WebUI
GET  /api/health      健康检查
GET  /api/metrics     总览 4 指标卡
GET  /api/predict     负荷预测（未来24h 外推 / 回测对照）
GET  /api/dt          数字孪生人群×设备分解
GET  /api/simulate    干预模拟（空调阈值滑杆 → 节能 MW/%）
POST /api/chat        AI 助手（Qwen 0.5B / 模板兜底）
POST /api/agent       能源 Agent（规划 → 多工具执行 → 可信汇总）
静态: / → frontend/
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import copy
import csv
import json
import time
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import (FINAL_RESULTS_PATH, METRICS, PROJECT_FACTS, FRONTEND_DIR, MODEL_PATH, QWEN_DIR,
                     REPLAY_SUMMARY_PATH,
                     DEEPSEEK_API_KEY, DEEPSEEK_MODEL, LLM_API_KEY, LLM_MODEL,
                     TAVILY_API_KEY, ENERGY_ALLOWED_DOMAINS, ENERGY_WEB_ENABLED)
from .replay import get_replay_summary, query_replay
from .state import get_runtime

app = FastAPI(title='城市脉搏 · 电力负荷预测与数字孪生', version='2.0.0')


@app.on_event('startup')
def _startup():
    t0 = time.time()
    rt = get_runtime()
    # 预热聊天引擎（后台加载 Qwen）
    from .chat import get_chat_engine
    get_chat_engine(rt)
    print(f'[startup] 缓存加载完成 {time.time()-t0:.1f}s | '
          f'模型 {os.path.basename(MODEL_PATH)} | Qwen {os.path.isdir(QWEN_DIR)} | '
          f'DeepSeek {DEEPSEEK_MODEL}/{bool(DEEPSEEK_API_KEY)}')


@app.get('/api/health')
def health():
    from .chat import get_chat_engine
    ce = get_chat_engine(get_runtime())
    return {'status': 'ok', 'service': 'urban-pulse', 'version': '2.0.0',
            'qwen_ready': ce.qwen_ready,
            'qwen_error': ce._load_error,
            'deepseek_configured': bool(LLM_API_KEY or DEEPSEEK_API_KEY),
            'deepseek_model': LLM_MODEL or DEEPSEEK_MODEL,
            'tavily_configured': bool(TAVILY_API_KEY),
            'agent_engine': 'agent-core',
            'semantic_layer': 'v2-six-slot',
            'tool_count': 14,
            'replay_available': os.path.isfile(REPLAY_SUMMARY_PATH),
            'energy_web_enabled': ENERGY_WEB_ENABLED,
            'energy_web_domain_count': len(ENERGY_ALLOWED_DOMAINS)}


@app.get('/api/metrics')
def metrics():
    with open(FINAL_RESULTS_PATH, encoding='utf-8-sig', newline='') as source:
        raw_scorecard = list(csv.DictReader(source))
    scorecard = [
        {k: row[k] for k in ('window', 'set', 'n_feat', 'epochs', 'mape', 'mae', 'rmse') if k in row}
        for row in raw_scorecard
    ]
    evolving = [row for row in scorecard if row['set'] == '演化DT']
    baseline = [row for row in scorecard if row['set'] == '无DT']
    mape = sum(float(row['mape']) for row in evolving) / len(evolving)
    baseline_mape = sum(float(row['mape']) for row in baseline) / len(baseline)
    covid_mape = next(float(row['mape']) for row in evolving if row['window'] == '2020H1')

    replay_summary = get_replay_summary()
    cov_one = round(float(replay_summary['interval_coverage']['calibrated_one_sided']['pct']), 2)
    cov_central = round(float(replay_summary['interval_coverage']['calibrated_central']['pct']), 2)
    cqr_cov = round(float(replay_summary['cqr_2019h2']['coverage_pct']), 1)

    cards = copy.deepcopy(METRICS)
    cards['mape']['value'] = round(mape, 2)
    cards['mape']['desc'] = f'演化孪生四窗口均值；2020H1 为 {covid_mape:.2f}%'
    cards['coverage']['value'] = cov_one
    cards['coverage']['desc'] = (
        f'48 天变化期单侧 {cov_one:.2f}%（双侧 {cov_central:.2f}%）；'
        f'2019H2 独立 CQR {cqr_cov:.1f}%'
    )
    return {'metrics': cards,
            'deployed': {'mape': round(mape, 2),
                         'coverage': cov_one,
                         'coverage_central': cov_central,
                         'cqr_2019h2_coverage': cqr_cov,
                         'baseline_mape': round(baseline_mape, 2),
                         'covid_mape': round(covid_mape, 2)},
            'facts': {'dataset': PROJECT_FACTS['dataset'],
                      'model': PROJECT_FACTS['model'],
                      'simulation': PROJECT_FACTS['simulation'],
                      'supplementary_replay': PROJECT_FACTS['supplementary_replay']},
            'scorecard': scorecard,
            'scope': 'V5 四窗口点预测来自 final_results_v3.csv；区间覆盖来自 48 天变化期校准与 2019H2 独立 CQR'}


@app.get('/api/predict')
def predict(mode: str = Query('history', pattern='^(history|next24|backtest)$'),
            hours: int = Query(24, ge=1, le=168),
            days: int = Query(14, ge=1, le=180)):
    from .forecast import predict_history, predict_next24, predict_backtest
    if mode == 'history':
        return predict_history(int(days))
    rt = get_runtime()
    if mode == 'next24':
        return predict_next24(rt, int(hours))
    return predict_backtest(rt, int(days))


@app.get('/api/dt')
def dt(mode: str = Query('next24', pattern='^(next24|date)$'),
       date: str | None = Query(None, description='YYYY-MM-DD')):
    from .dt_api import decomposition
    rt = get_runtime()
    try:
        return decomposition(rt, mode, date)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get('/api/simulate')
def simulate(delta: float = Query(1.0, ge=-3, le=4),
             window: str = Query('annual', pattern='^(annual|high|summer|winter|forecast)$'),
             kind: str = Query('cool', pattern='^(cool|heat)$'),
             shutdown: bool = Query(False)):
    from .simulate import simulate as run_sim
    return run_sim(get_runtime(), delta=delta, window=window, kind=kind, shutdown=shutdown)


@app.get('/api/replay')
def replay(preset: str = Query('peak', pattern='^(all|peak|reserve|custom)$'),
           start_date: str | None = Query(None, description='YYYY-MM-DD'),
           end_date: str | None = Query(None, description='YYYY-MM-DD')):
    try:
        return query_replay(preset=preset, start_date=start_date, end_date=end_date)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))


@app.post('/api/chat')
def chat(body: dict):
    msg = (body.get('message') or '').strip()
    if not msg:
        raise HTTPException(400, 'message 不能为空')
    from .chat import get_chat_engine
    return get_chat_engine(get_runtime()).answer(msg)


@app.post('/api/agent')
def agent(body: dict):
    msg = (body.get('message') or '').strip()
    if not msg:
        raise HTTPException(400, 'message 不能为空')
    from .agent import run_energy_agent
    history = body.get('history') or []
    if not isinstance(history, list):
        raise HTTPException(400, 'history 必须是数组')
    table_id = body.get('table_id')
    return run_energy_agent(get_runtime(), msg, body.get('session_id'), history, table_id=table_id)


@app.post('/api/agent/stream')
def agent_stream(body: dict):
    msg = (body.get('message') or '').strip()
    if not msg:
        raise HTTPException(400, 'message 不能为空')
    from .agent import stream_energy_agent
    history = body.get('history') or []
    if not isinstance(history, list):
        raise HTTPException(400, 'history 必须是数组')
    table_id = body.get('table_id')
    rt = get_runtime()

    def _event_generator():
        try:
            for event in stream_energy_agent(rt, msg, body.get('session_id'), history, table_id=table_id):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_event = {'type': 'error', 'error': str(exc)}
            yield f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.post('/api/agent/upload_table')
def upload_table(body: dict):
    filename = str(body.get('filename') or 'uploaded.csv').strip()
    content = body.get('content')
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(400, '表格文本内容不能为空（支持 CSV/TSV 文本）。')
    from .agent_core.tabular_analyzer import TableAnalyzerError, ingest_table_bytes
    try:
        return ingest_table_bytes(filename, content.encode('utf-8'))
    except TableAnalyzerError as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------- 静态前端 ----------
if os.path.isdir(FRONTEND_DIR):
    app.mount('/static', StaticFiles(directory=os.path.join(FRONTEND_DIR, 'static')),
              name='static')

    @app.get('/')
    def index():
        return FileResponse(os.path.join(FRONTEND_DIR, 'index.html'))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app.main:app', host='127.0.0.1', port=8001, reload=False)
