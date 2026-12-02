# -*- coding: utf-8 -*-
"""全局配置与路径"""
import os

WEBUI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(WEBUI_DIR)

# 本地密钥文件（不依赖 python-dotenv）。`.env` 不提交，`.env.example` 仅保留空值。
_env_path = os.path.join(WEBUI_DIR, '.env')
if os.path.isfile(_env_path):
    with open(_env_path, 'r', encoding='utf-8') as _env_file:
        for _line in _env_file:
            _line = _line.strip()
            if not _line or _line.startswith('#') or '=' not in _line:
                continue
            _key, _value = _line.split('=', 1)
            os.environ.setdefault(_key.strip(), _value.strip().strip('"').strip("'"))
CACHE_DIR = os.path.join(WEBUI_DIR, 'cache')
FRONTEND_DIR = os.path.join(WEBUI_DIR, 'frontend')
# v3 最终部署模型：负荷上下文 1 维 + 16 个特征，hidden 96，内嵌缩放参数。
MODEL_PATH = os.path.join(PROJECT_DIR, 'models', 'v3_deploy.pth')
QWEN_DIR = os.path.join(WEBUI_DIR, 'models', 'qwen2.5-0.5b-instruct')
DATA_PATH = os.path.join(PROJECT_DIR, 'data', 'continuous dataset.csv')
PREDICTIONS_PATH = os.path.join(CACHE_DIR, 'predictions_2020H1.csv')
DT_EVO_PATH = os.path.join(CACHE_DIR, 'dt_evo.csv')
FINAL_RESULTS_PATH = os.path.join(CACHE_DIR, 'final_results_v3.csv')
REPLAY_DIR = os.path.join(PROJECT_DIR, 'data', 'webui_ready')
REPLAY_SUMMARY_PATH = os.path.join(REPLAY_DIR, 'replay_summary.json')
REPLAY_HOURLY_PATH = os.path.join(REPLAY_DIR, 'replay_hourly.csv')
REPLAY_DAILY_PATH = os.path.join(REPLAY_DIR, 'reserve_daily.csv')
CQR_2019H2_COMPARISON_PATH = os.path.join(
    PROJECT_DIR, 'data', 'frozen', 'audit_cqr', '2019H2_DT_20261125_162324', 'comparison.csv'
)

# DeepSeek / OpenAI-compatible 规划与通用对话配置；所有项目业务数字仍由本地工具产生。
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY', '').strip()
DEEPSEEK_BASE_URL = os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
DEEPSEEK_MODEL = os.getenv('DEEPSEEK_MODEL', 'deepseek-v4-flash').strip()
DEEPSEEK_TIMEOUT = float(os.getenv('DEEPSEEK_TIMEOUT', '45'))
LLM_API_KEY = os.getenv('LLM_API_KEY', DEEPSEEK_API_KEY).strip()
LLM_BASE_URL = os.getenv('LLM_BASE_URL', DEEPSEEK_BASE_URL).rstrip('/')
LLM_MODEL = os.getenv('LLM_MODEL', DEEPSEEK_MODEL).strip()
TAVILY_API_KEY = os.getenv('TAVILY_API_KEY', '').strip()
TAVILY_BASE_URL = os.getenv('TAVILY_BASE_URL', 'https://api.tavily.com').rstrip('/')

# 受限联网研究：只读公开网页，仅允许下列能源/政府/科研权威域名。
_DEFAULT_ENERGY_DOMAINS = (
    'gov.cn,nea.gov.cn,ndrc.gov.cn,sgcc.com.cn,csg.cn,cec.org.cn,'
    'iea.org,irena.org,energy.gov,nrel.gov,ipcc.ch,un.org,worldbank.org,'
    'wmo.int,data.mendeley.com,open-meteo.com,arxiv.org,doi.org,crossref.org,api.crossref.org'
)
ENERGY_WEB_ENABLED = os.getenv('ENERGY_WEB_ENABLED', 'true').lower() in ('1', 'true', 'yes', 'on')
ENERGY_WEB_TIMEOUT = float(os.getenv('ENERGY_WEB_TIMEOUT', '12'))
ENERGY_WEB_MAX_BYTES = int(os.getenv('ENERGY_WEB_MAX_BYTES', '1500000'))
ENERGY_WEB_MAX_TEXT = int(os.getenv('ENERGY_WEB_MAX_TEXT', '12000'))
ENERGY_ALLOWED_DOMAINS = tuple(
    domain.strip().lower().lstrip('.')
    for domain in os.getenv('ENERGY_ALLOWED_DOMAINS', _DEFAULT_ENERGY_DOMAINS).split(',')
    if domain.strip()
)

SEQ_LEN = 24

# 竞赛验收的唯一事实口径。回答层只能引用这些常量或真实接口返回值。
PROJECT_FACTS = {
    'data_cutoff': '2020-06-27',
    'dataset': {
        'country': '巴拿马',
        'load_source': 'CND 国家负荷调度中心',
        'source': 'Mendeley Data',
        'doi': '10.17632/byx7sztj59.1',
        'period': '2015-01-03 至 2020-06-27',
        'rows': 48048,
        'timezone': 'UTC-05:00',
        'weather': 'ECMWF ERA5 再分析（Tocumen / Santiago / David）',
        'population_source': '世界银行 WDI 人口统计',
    },
    'model': {
        'name': '分位数 LSTM',
        'input_dim': 17,
        'feature_dim': 16,
        'calendar_dim': 8,
        'dynamics_dim': 7,
        'twin_dim': 1,
        'layers': 2,
        'hidden': 96,
        'batch': 64,
        'epochs': 30,
        'seed': 42,
        'quantiles': ['q0.1', 'q0.5', 'q0.9'],
        'cohorts': 6,
        'devices': 9,
    },
    'formal_metrics': {
        'mape': 1.367,
        'baseline_mape': 1.470,
        'coverage': 91.75,
        'coverage_central': 90.97,
        'cqr_2019h2_coverage': 87.27,
        'cqr_2019h2_width_mw': 53.47,
        'coverage_scope': '2020-03-26 至 2020-05-12 变化期 48 天滚动校准（单侧 91.75%，双侧 90.97%）；2019H2 独立归一化 CQR 复核为 87.27%',
        'half_width_min': 0.2688,
        'half_width_max': 0.3574,
        'covid_mape': 1.846,
        'corr': 0.685,
        'static_corr': 0.5054,
    },
    'supplementary_replay': {
        'window': '2020-03-26 00:00 至 2020-05-12 23:00',
        'n_days': 48,
        'n_hours': 1152,
        'point_metrics': {
            'no_twin_mw': {'mape_pct': 2.660, 'peak_size_mae_mw': 20.89, 'true_peak_hour_mae_mw': 38.75, 'near_peak_mae_mw': 31.83, 'peak_time_error_h': 4.13},
            'service_twin_mw': {'mape_pct': 2.446, 'peak_size_mae_mw': 17.10, 'true_peak_hour_mae_mw': 32.73, 'near_peak_mae_mw': 28.99, 'peak_time_error_h': 4.17},
            'peak20_mw': {'mape_pct': 2.254, 'peak_size_mae_mw': 12.05, 'true_peak_hour_mae_mw': 18.91, 'near_peak_mae_mw': 21.06, 'peak_time_error_h': 2.56},
        },
        'interval_coverage': {
            'lstm_raw_one_sided': {'covered_hours': 833, 'pct': 72.31},
            'shifted_lstm_one_sided': {'covered_hours': 899, 'pct': 78.04},
            'calibrated_one_sided': {'covered_hours': 1057, 'pct': 91.75},
            'calibrated_central': {'covered_hours': 1048, 'pct': 90.97},
        },
        'reserve_replay': {
            'A': {'supply_coverage_pct': 73.35, 'gap_hours': 307, 'gap_mwh': 4166.28, 'max_gap_mw': 47.87},
            'B': {'supply_coverage_pct': 82.73, 'gap_hours': 199, 'gap_mwh': 2147.61, 'max_gap_mw': 40.70},
            'C': {'supply_coverage_pct': 91.75, 'gap_hours': 95, 'gap_mwh': 866.00, 'max_gap_mw': 33.99},
            'shared_budget_mw_h': 28926.25,
            'b_to_c_gap_reduction_pct': 59.68,
            'b_to_c_extra_covered_hours': 104,
            'cap_mw': 60,
        },
        'scope': '48天负荷变化期独立历史回放（与城市脉搏数据库四窗口平均 1.37% 分口径统计；缺口为同预算模拟值）',
    },
    'simulation': {
        'annual': {'mw': 32.1, 'pct': 12.5, 'label': '全年'},
        'high': {'mw': 42.5, 'pct': 15.6, 'label': '高温季 6–8 月'},
        'winter': {'mw': 19.5, 'pct': 8.2, 'label': '12–2 月'},
        'disclaimer': '数据剖面模拟结果，不代表真实城市节能结论',
    },
    'ablation': {
        '2018H2': {'baseline_mape': 1.080, 'twin_mape': 1.084},
        '2019H1': {'baseline_mape': 1.533, 'twin_mape': 1.314},
        '2019H2': {'baseline_mape': 1.293, 'twin_mape': 1.225},
        '2020H1': {'baseline_mape': 1.972, 'twin_mape': 1.846},
        'mean': {'baseline_mape': 1.470, 'twin_mape': 1.367},
    },
    # predictions_2020H1.csv 样例曲线的直接统计，不与多窗口成绩单混用。
    'backtest_demo': {'mape': 2.348, 'coverage': 69.3, 'r2': 0.9603},
    'data_audit': {
        'climate': '审计发现源数据温度列的季节剖面与当地真实气候常识不完全一致',
        'weather_role': '三城 ERA5 气象用于数字孪生与策略模拟，不进入 LSTM 输入',
        'impact': '该问题不影响不含气象输入的 LSTM 点预测精度；所有节能数字降级标注为数据剖面模拟结果。',
    },
}

# 总览页 4 指标卡 —— 申报书/README 发布口径，全部经本机实跑复现
METRICS = {
    'mape': {'value': 1.37, 'unit': '%', 'label': '四窗口平均 MAPE',
             'desc': '演化孪生四窗口均值；2020H1 为 1.85%'},
    'coverage': {'value': 91.75, 'unit': '%', 'label': '校准单侧覆盖',
                 'prefix': '',
                 'desc': '48 天变化期单侧 91.75%（双侧 90.97%）；2019H2 独立 CQR 87.3%'},
    'corr': {'value': 0.685, 'unit': '', 'label': '孪生相关性',
             'desc': '演化孪生 vs 真实负荷，静态孪生为 0.5054'},
    'saving': {
        'value': PROJECT_FACTS['simulation']['annual']['pct'], 'unit': '%',
        'label': '空调+1°C 节能',
        'desc': (f"数据剖面模拟：全年 {PROJECT_FACTS['simulation']['annual']['mw']} MW；"
                 f"高温季(6-8月) {PROJECT_FACTS['simulation']['high']['mw']} MW / "
                 f"{PROJECT_FACTS['simulation']['high']['pct']}%。"
                 f"{PROJECT_FACTS['simulation']['disclaimer']}"),
    },
}
