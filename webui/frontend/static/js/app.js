/* ===== 城市脉搏 · 前端应用 ===== */
const { createApp, ref, computed, onMounted, nextTick } = Vue;

const C = {
  cyan: '#2d2526', green: '#8a6b52', orange: '#a67554',
  purple: '#855a5c', red: '#c00000', gray: '#2d2526', dim: '#6e6260',
  text: '#231d1e', panel: '#ffffff', line: '#e5dfdf',
};
const COHORT_COLORS = {
  '上班族': '#b81414', '学生': '#d45448', '老年人': '#96544e',
  '居家办公': '#8a6b52', '商业服务': '#6b5e5c', '工业人口': '#2d2526',
};
const DEVICE_COLORS = {
  '照明': '#b8aba8', '空调_制冷': '#b81414', '空调_制热': '#d95c4e',
  '冰箱': '#847876', '烹饪': '#a67554', '热水': '#c29263',
  '电子设备': '#855a5c', '洗衣烘干': '#6e756a', '工业设备': '#2d2526',
};

// 所有图表数值在展示层统一收口，避免 JS 二进制浮点尾数进入 tooltip。
const formatChartValue = (value, digits = 1, unit = '') => {
  if (value === null || value === undefined || value === '') return '—';
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return '—';
  const suffix = unit ? ` ${unit}` : '';
  return `${numeric.toFixed(digits)}${suffix}`;
};
const formatMw = (value) => formatChartValue(value, 1, 'MW');
const formatMwPrecise = (value) => formatChartValue(value, 2, 'MW');
const formatPercent = (value) => {
  const formatted = formatChartValue(value, 1);
  return formatted === '—' ? formatted : `${formatted}%`;
};

createApp({
  setup() {
    const tab = ref('overview');
    const pages = [
      { id: 'overview', code: '01', name: '系统总览', sub: '指标与双端架构', en: 'OVERVIEW', title: '城市脉搏决策总览', guide: '巴拿马全国负荷概率预测、孪生解释与需求响应模拟。' },
      { id: 'forecast', code: '02', name: '负荷预测', sub: '分位数区间与外推', en: 'LOAD FORECAST', title: '分位数负荷预测', guide: '2020H1 实测负荷、纠偏中位数与校准预测区间。' },
      { id: 'dt', code: '03', name: '数字孪生', sub: '人群与设备溯源', en: 'DIGITAL TWIN', title: '演化人群与设备数字孪生', guide: '6 类人群 × 9 类设备行为状态机负荷溯源。' },
      { id: 'sim', code: '04', name: '干预模拟', sub: '空调阈值沙盘', en: 'POLICY LAB', title: '需求响应策略沙盘', guide: '调节空调制冷阈值，实时对比干预前后负荷与削峰效果。' },
      { id: 'replay', code: '05', name: '变化期回放', sub: '数字孪生校准与区间备用', en: 'LOAD CHANGE REPLAY', title: '负荷变化期历史回放', guide: '2020-03-26 至 2020-05-12（48 天）点预测校准与等预算区间备用回放。' },
      { id: 'chat', code: '06', name: 'AI 助手', sub: '本地问答与智能体', en: 'ENERGY AGENT', title: '可溯源能源智能体', guide: '自然语言提问，本地引擎与受控工具核验输出。' },
    ];
    const currentPage = computed(() => pages.find((p) => p.id === tab.value) || pages[0]);
    const systemClock = ref('');
    const metricList = ref([]);
    const deployedInfo = ref(null);
    const systemFacts = ref(null);
    const finalScorecard = ref([]);
    const finalScorecardSummary = ref(null);
    const qwenReady = ref(false);
    const healthOk = ref(false);
    const toast = ref('');
    const charts = {};
    const apiList = computed(() => [
      { icon: 'PF', path: '/api/predict', desc: '分位数预测区间 · 历史回放与外推', state: healthOk.value ? 'ready' : 'waiting', label: healthOk.value ? '就绪' : '等待' },
      { icon: 'DT', path: '/api/dt', desc: '人群 × 设备解释分解', state: healthOk.value ? 'ready' : 'waiting', label: healthOk.value ? '就绪' : '等待' },
      { icon: 'PL', path: '/api/simulate', desc: '政策参数 · 即时演算', state: healthOk.value ? 'ready' : 'waiting', label: healthOk.value ? '就绪' : '等待' },
      { icon: 'RP', path: '/api/replay', desc: '48 天变化期峰值与逐时备用回放', state: healthOk.value ? 'ready' : 'waiting', label: healthOk.value ? '就绪' : '等待' },
      { icon: 'AI', path: '/api/chat', desc: '意图路由 · 本地规则核查', state: qwenReady.value ? 'ready' : 'fallback', label: qwenReady.value ? 'Qwen' : '规则' },
      { icon: 'AG', path: '/api/agent', desc: '多工具规划 · 本地计算与受限研究', state: healthOk.value ? 'ready' : 'waiting', label: healthOk.value ? '就绪' : '等待' },
    ]);

    // ---- 负荷预测 ----
    const fcMode = ref('history');
    const fcDays = ref(30);
    const fcHours = ref(24);
    const fcShowRawQ = ref(true);
    const fcAutoScale = ref(true);
    const showScorecard = ref(false);
    const fcData = ref(null);
    const fcNote = ref('');
    const fcLoading = ref(false);
    const fcError = ref('');

    // ---- 数字孪生 ----
    const dtMode = ref('next24');
    const dtDate = ref('2020-02-19');
    const dtQuickDates = [
      { date: '2019-07-15', label: '2019-07-15 高温季' },
      { date: '2020-02-19', label: '2020-02-19 常规日' },
      { date: '2020-04-15', label: '2020-04-15 疫情期' },
    ];
    const dtData = ref(null);
    const dtSelCohort = ref('');
    const dtLoading = ref(false);
    const dtMarkTime = ref(null);
    const dtCohortSummary = computed(() => {
      if (!dtData.value || !dtSelCohort.value) return null;
      const series = dtData.value.cohort_series[dtSelCohort.value] || [];
      if (!series.length) return null;
      const avg = series.reduce((a, b) => a + Number(b), 0) / series.length;
      return { avg: avg.toFixed(1), peak: Math.max(...series.map(Number)).toFixed(1) };
    });
    const dtTopDevices = computed(() => {
      if (!dtData.value || !dtSelCohort.value) return [];
      const bd = dtData.value.breakdown[dtSelCohort.value];
      if (!bd) return [];
      const avgs = Object.keys(bd).map((name) => {
        const arr = bd[name] || [];
        const avg = arr.length ? arr.reduce((a, b) => a + Number(b), 0) / arr.length : 0;
        return { name, avg };
      });
      const totalAvg = avgs.reduce((s, d) => s + d.avg, 0);
      return avgs
        .sort((a, b) => b.avg - a.avg)
        .slice(0, 3)
        .map((d) => ({
          name: d.name,
          avg: d.avg.toFixed(1),
          share: totalAvg > 0 ? (d.avg / totalAvg * 100).toFixed(1) : '0.0',
        }));
    });

    // ---- 干预模拟 ----
    const simWin = ref('annual');
    const simDelta = ref('1.0');
    const simPresets = [-2, -1, 1, 2, 3];
    const simData = ref(null);
    const simLoading = ref(false);
    const simPeakDesc = computed(() => {
      if (!simData.value) return '';
      const dir = simData.value.savings_mw < 0 ? '最大增负荷小时' : '最大削减小时';
      const winNames = { annual: '全年', high: '6—8 月', summer: '6—8 月', winter: '12—2 月', forecast: '未来 24h' };
      return `${winNames[simData.value.window] || '当前窗口'}${dir}`;
    });
    let simTimer = null;

    // ---- 负荷变化期回放 ----
    const replayView = ref('peak');
    const replayPreset = ref('peak');
    const replayDate = ref('2020-04-16');
    const replayData = ref(null);
    const replayLoading = ref(false);
    const replayShowUpper = ref(false);
    const replayShowBand = ref(false);
    const replayShowRawQ90 = ref(false);
    const replayKpis = computed(() => {
      if (!replayData.value || !replayData.value.summary) return [];
      const sum = replayData.value.summary;
      if (replayView.value === 'peak') {
        const pm = sum.point_metrics || {};
        const base = pm.no_twin_mw;
        const cal = pm.peak20_mw;
        if (!base || !cal) return [];
        const pctDrop = (a, b) => (((1 - b / a) * 100)).toFixed(1);
        return [
          {
            key: 'mape_improve',
            accent: true,
            label: '总体误差 MAPE 改进',
            value: `-${pctDrop(base.mape_pct, cal.mape_pct)}`,
            unit: '%',
            desc: `数字孪生校准 ${cal.mape_pct.toFixed(2)}% vs 无孪生 ${base.mape_pct.toFixed(2)}%`,
          },
          {
            key: 'peak_size_improve',
            accent: true,
            label: '日峰值大小 MAE 改进',
            value: `-${pctDrop(base.peak_size_mae_mw, cal.peak_size_mae_mw)}`,
            unit: '%',
            desc: `${cal.peak_size_mae_mw.toFixed(2)} vs ${base.peak_size_mae_mw.toFixed(2)} MW · 减少 ${(base.peak_size_mae_mw - cal.peak_size_mae_mw).toFixed(2)} MW`,
          },
          {
            key: 'peak_hour_improve',
            accent: true,
            label: '实测峰时 MAE 改进',
            value: `-${pctDrop(base.true_peak_hour_mae_mw, cal.true_peak_hour_mae_mw)}`,
            unit: '%',
            desc: `${cal.true_peak_hour_mae_mw.toFixed(2)} vs ${base.true_peak_hour_mae_mw.toFixed(2)} MW · 减少 ${(base.true_peak_hour_mae_mw - cal.true_peak_hour_mae_mw).toFixed(2)} MW`,
          },
          {
            key: 'peak_time_improve',
            accent: true,
            label: '峰时定位偏差改进',
            value: `-${pctDrop(base.peak_time_error_h, cal.peak_time_error_h)}`,
            unit: '%',
            desc: `${cal.peak_time_error_h.toFixed(2)} vs ${base.peak_time_error_h.toFixed(2)} h · 近峰 MAE 降 ${pctDrop(base.near_peak_mae_mw, cal.near_peak_mae_mw)}%`,
          },
        ];
      }
      const ic = sum.interval_coverage || {};
      const rr = sum.reserve_replay || {};
      const st = rr.strategies || {};
      const stA = st.A;
      const stB = st.B;
      const stC = st.C;
      if (!ic.calibrated_one_sided || !ic.lstm_raw_one_sided || !stA || !stB || !stC) return [];
      const pctDrop = (a, b) => (((1 - b / a) * 100)).toFixed(1);
      return [
        {
          key: 'cov_improve',
          accent: true,
          label: '单侧覆盖率提升',
          value: `+${(ic.calibrated_one_sided.pct - ic.lstm_raw_one_sided.pct).toFixed(2)}`,
          unit: '百分点',
          desc: `校准覆盖 ${ic.calibrated_one_sided.pct.toFixed(2)}% vs 原生 q90 ${ic.lstm_raw_one_sided.pct.toFixed(2)}% · 双侧 ${ic.calibrated_central.pct.toFixed(2)}%`,
        },
        {
          key: 'gap_mwh_improve',
          accent: true,
          label: '等预算模拟缺口降幅',
          value: `-${Number(rr.b_to_c_gap_reduction_pct).toFixed(1)}`,
          unit: '%',
          desc: `${stC.gap_mwh.toFixed(1)} vs ${stB.gap_mwh.toFixed(1)} MWh · 较无孪生降 ${pctDrop(stA.gap_mwh, stC.gap_mwh)}%`,
        },
        {
          key: 'gap_hours_improve',
          accent: true,
          label: '缺口小时数降幅',
          value: `-${pctDrop(stB.gap_hours, stC.gap_hours)}`,
          unit: '%',
          desc: `${stC.gap_hours}h vs ${stB.gap_hours}h · 等预算多覆盖 ${rr.b_to_c_extra_covered_hours}h`,
        },
        {
          key: 'max_gap_improve',
          accent: true,
          label: '最大小时缺口降幅',
          value: `-${pctDrop(stB.max_gap_mw, stC.max_gap_mw)}`,
          unit: '%',
          desc: `${stC.max_gap_mw.toFixed(2)} vs ${stB.max_gap_mw.toFixed(2)} MW · 较无孪生降 ${pctDrop(stA.max_gap_mw, stC.max_gap_mw)}%`,
        },
      ];
    });
    const replayReserveRows = computed(() => {
      const st = replayData.value && replayData.value.summary &&
        replayData.value.summary.reserve_replay && replayData.value.summary.reserve_replay.strategies;
      if (!st) return [];
      const meta = [
        { key: 'A', label: '无孪生＋均匀备用', highlight: false },
        { key: 'B', label: '孪生校准＋均匀备用', highlight: false },
        { key: 'C', label: '孪生校准＋区间备用', highlight: true },
      ];
      return meta
        .filter((m) => st[m.key])
        .map((m) => ({
          label: m.label,
          highlight: m.highlight,
          supply_coverage_pct: st[m.key].supply_coverage_pct,
          gap_hours: st[m.key].gap_hours,
          gap_mwh: st[m.key].gap_mwh,
          max_gap_mw: st[m.key].max_gap_mw,
        }));
    });

    // ---- 聊天 ----
    const chatMsgs = ref([]);
    const chatInput = ref('');
    const chatBusy = ref(false);
    const chatStatus = ref('Qwen 加载中…');
    const chatBody = ref(null);
    const suggestQ = [
      '明天几点用电高峰？',
      '空调阈值调高1度能省多少？',
      '封控期峰值校正和区间备用效果如何？',
      '我的预测准确吗？',
    ];

    // ---- 双助手：本地小模型 + 受限能源 Agent ----
    const assistantMode = ref('local');
    const agentInput = ref('');
    const agentBusy = ref(false);
    const agentStreaming = ref(false);
    const agentModelStatus = ref('检测 DeepSeek 配置…');
    const agentOnlineStatus = ref('');
    const agentRun = ref([]);
    const expandedAgentStep = ref(null);
    const agentCompletedCount = computed(() => agentRun.value.filter((step) => step.status === 'completed').length);
    const agentBody = ref(null);
    const uploadedTable = ref(null);
    const tableFileInput = ref(null);
    const expandedSemanticMsgs = ref({});

    function escapeHtml(text) {
      return String(text ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function renderInlineMarkdown(text) {
      return escapeHtml(text)
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>')
        .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    }

    function renderMarkdown(content) {
      if (typeof content !== 'string' || !content.trim()) return '';
      const lines = content.replace(/\r\n?/g, '\n').replace(/<br\s*\/?>/gi, '\n').split('\n');
      const html = [];
      let paragraph = [];
      let listType = null;
      let listItems = [];
      let inCodeBlock = false;
      let codeLines = [];
      let codeLang = '';
      let tableRows = [];

      const flushParagraph = () => {
        if (!paragraph.length) return;
        html.push(`<p>${paragraph.map((line) => renderInlineMarkdown(line)).join('<br>')}</p>`);
        paragraph = [];
      };
      const flushList = () => {
        if (!listItems.length) return;
        const tag = listType === 'ol' ? 'ol' : 'ul';
        html.push(`<${tag}>${listItems.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join('')}</${tag}>`);
        listItems = [];
        listType = null;
      };
      const flushCodeBlock = () => {
        if (!inCodeBlock) return;
        const cls = codeLang ? ` class="language-${escapeHtml(codeLang)}"` : '';
        html.push(`<pre><code${cls}>${escapeHtml(codeLines.join('\n'))}</code></pre>`);
        inCodeBlock = false;
        codeLines = [];
        codeLang = '';
      };
      const isTableSeparator = (line) => /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(line.trim());
      const parseTableRow = (line) => {
        const trimmed = line.trim();
        if (!trimmed.includes('|')) return null;
        const cells = trimmed.replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());
        return cells.length >= 2 ? cells : null;
      };
      const flushTable = () => {
        if (!tableRows.length) return;
        const [header, ...bodyRows] = tableRows;
        const headHtml = `<tr>${header.map((c) => `<th>${renderInlineMarkdown(c)}</th>`).join('')}</tr>`;
        const bodyHtml = bodyRows
          .map((row) => `<tr>${row.map((c) => `<td>${renderInlineMarkdown(c)}</td>`).join('')}</tr>`)
          .join('');
        html.push(`<table><thead>${headHtml}</thead><tbody>${bodyHtml}</tbody></table>`);
        tableRows = [];
      };

      for (let idx = 0; idx < lines.length; idx += 1) {
        const line = lines[idx];
        const fence = line.trim().match(/^(`{3,}|~{3,})\s*([A-Za-z0-9_+.-]*)\s*$/);
        if (fence) {
          flushParagraph();
          flushList();
          flushTable();
          if (inCodeBlock) flushCodeBlock();
          else {
            inCodeBlock = true;
            codeLines = [];
            codeLang = fence[2] || '';
          }
          continue;
        }
        if (inCodeBlock) {
          codeLines.push(line);
          continue;
        }
        const trimmed = line.trim();
        if (!trimmed) {
          flushParagraph();
          flushList();
          flushTable();
          continue;
        }
        const tableRow = parseTableRow(line);
        if (tableRow) {
          const nextLine = lines[idx + 1];
          if (!tableRows.length && nextLine && isTableSeparator(nextLine)) {
            flushParagraph();
            flushList();
            tableRows.push(tableRow);
            continue;
          }
          if (tableRows.length) {
            if (isTableSeparator(line)) continue;
            tableRows.push(tableRow);
            continue;
          }
        } else if (tableRows.length) {
          flushTable();
        }
        const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
        if (heading) {
          flushParagraph();
          flushList();
          flushTable();
          const lvl = heading[1].length;
          html.push(`<h${lvl}>${renderInlineMarkdown(heading[2])}</h${lvl}>`);
          continue;
        }
        if (/^---+$/.test(trimmed) || /^\*\*\*+$/.test(trimmed)) {
          flushParagraph();
          flushList();
          flushTable();
          html.push('<hr>');
          continue;
        }
        const quote = trimmed.match(/^>\s?(.*)$/);
        if (quote) {
          flushParagraph();
          flushList();
          flushTable();
          html.push(`<blockquote>${renderInlineMarkdown(quote[1])}</blockquote>`);
          continue;
        }
        const ol = trimmed.match(/^\d+\.\s+(.*)$/);
        if (ol) {
          flushParagraph();
          flushTable();
          if (listType && listType !== 'ol') flushList();
          listType = 'ol';
          listItems.push(ol[1]);
          continue;
        }
        const ul = trimmed.match(/^[-*+]\s+(.*)$/);
        if (ul) {
          flushParagraph();
          flushTable();
          if (listType && listType !== 'ul') flushList();
          listType = 'ul';
          listItems.push(ul[1]);
          continue;
        }
        flushList();
        flushTable();
        paragraph.push(trimmed);
      }
      flushParagraph();
      flushList();
      flushTable();
      flushCodeBlock();
      return html.join('');
    }
    const agentSuggestQ = [
      '查 2020-06-22 负荷高峰、同一时刻的孪生构成，并比较空调调高 1°C 和 2°C 的节能效果',
      '总结 2020 负荷变化期 48 天峰值校正与区间逐时备用的回放效果，说明与城市脉搏数据库口径的区别',
      '展示城市脉搏能源知识图谱：分位数LSTM、演化孪生与空调策略是如何关联的？',
      '检索国家能源局近期人工智能+能源政策，并给出来源',
    ];
    const makeAgentSession = () => ({
      id: `energy-${Date.now()}-${Math.random().toString(16).slice(2, 7)}`,
      title: '新建能源任务', messages: [], updatedAt: Date.now(), plan: [],
    });
    const cleanLegacyEngineLabel = (text) => {
      if (typeof text !== 'string' || !text) return text;
      return text
        .replace(/\b[A-Za-z]{4}Claw(?:\s+Agent)?\s+Loop\b/gi, '多轮工具调用')
        .replace(/\b[A-Za-z]{4}Claw\s*(?=通用对话内核)/gi, '')
        .replace(/\b[A-Za-z]{4}Claw\b/gi, '通用智能体')
        .replace(/\b[a-z]{4}claw-core\b/gi, 'agent-core');
    };
    const readAgentSessions = () => {
      try {
        const saved = JSON.parse(localStorage.getItem('urban-pulse-agent-sessions') ||
          localStorage.getItem('zhiluan-agent-sessions') || '[]');
        if (Array.isArray(saved) && saved.length) {
          let dirty = false;
          saved.forEach((session) => {
            if (Array.isArray(session && session.messages)) {
              session.messages.forEach((msg) => {
                ['guardrail', 'meta', 'text', 'reportMarkdown'].forEach((field) => {
                  if (typeof msg[field] === 'string') {
                    const cleaned = cleanLegacyEngineLabel(msg[field]);
                    if (cleaned !== msg[field]) {
                      msg[field] = cleaned;
                      dirty = true;
                    }
                  }
                });
              });
            }
            if (Array.isArray(session && session.plan)) {
              session.plan.forEach((step) => {
                ['boundary', 'summary'].forEach((field) => {
                  if (typeof step[field] === 'string') {
                    const cleaned = cleanLegacyEngineLabel(step[field]);
                    if (cleaned !== step[field]) {
                      step[field] = cleaned;
                      dirty = true;
                    }
                  }
                });
              });
            }
          });
          if (dirty) {
            try { localStorage.setItem('urban-pulse-agent-sessions', JSON.stringify(saved.slice(0, 8))); }
            catch (e) { /* 隐私模式下忽略写入失败 */ }
          }
          return saved;
        }
      } catch (e) { /* 本地记录损坏时新建，不影响主流程 */ }
      return [makeAgentSession()];
    };
    const agentSessions = ref(readAgentSessions());
    const activeAgentSessionId = ref(agentSessions.value[0].id);
    const activeAgentSession = computed(() =>
      agentSessions.value.find((session) => session.id === activeAgentSessionId.value) || agentSessions.value[0]);
    const agentSessionMenu = ref({ visible: false, x: 0, y: 0, sessionId: '' });
    const contextAgentSession = computed(() =>
      agentSessions.value.find((session) => session.id === agentSessionMenu.value.sessionId) || null);
    const persistAgentSessions = () => {
      try { localStorage.setItem('urban-pulse-agent-sessions', JSON.stringify(agentSessions.value.slice(0, 8))); }
      catch (e) { /* 隐私模式下保持内存会话 */ }
    };
    function closeAgentSessionMenu() {
      agentSessionMenu.value = { visible: false, x: 0, y: 0, sessionId: '' };
    }
    function openAgentSessionMenu(event, session) {
      if (!event || !session) return;
      event.preventDefault();
      event.stopPropagation();
      const rect = event.currentTarget.getBoundingClientRect();
      const width = 136;
      const height = 82;
      const margin = 10;
      const anchorX = event.type === 'contextmenu' ? event.clientX : rect.right;
      const anchorY = event.type === 'contextmenu' ? event.clientY : rect.bottom;
      agentSessionMenu.value = {
        visible: true,
        x: Math.max(margin, Math.min(anchorX, window.innerWidth - width - margin)),
        y: Math.max(margin, Math.min(anchorY, window.innerHeight - height - margin)),
        sessionId: session.id,
      };
    }
    function createAgentSession() {
      closeAgentSessionMenu();
      const session = makeAgentSession();
      agentSessions.value.unshift(session);
      activeAgentSessionId.value = session.id;
      agentRun.value = [];
      expandedAgentStep.value = null;
      persistAgentSessions();
      scrollAgent();
    }
    function selectAgentSession(id) {
      closeAgentSessionMenu();
      activeAgentSessionId.value = id;
      const session = activeAgentSession.value;
      agentRun.value = (session && session.plan) || [];
      expandedAgentStep.value = null;
      expandedSemanticMsgs.value = {};
      scrollAgent();
      nextTick(() => renderAgentCharts());
    }
    const agentChartDomId = (sid, msgIdx, chartIdx) => `agent-chart-${sid}-${msgIdx}-${chartIdx}`;
    function provenanceBadges(msg) {
      const list = Array.isArray(msg && msg.provenances) ? msg.provenances : [];
      const seen = new Set();
      return list.filter((item) => {
        if (!item || !item.data_type) return false;
        const key = `${item.data_type}:${item.data_type_label || ''}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
    }
    function toggleSemanticDetail(idx) {
      expandedSemanticMsgs.value[idx] = !expandedSemanticMsgs.value[idx];
    }
    function formatSemanticParams(params) {
      if (!params || typeof params !== 'object') return '—';
      const parts = [];
      if (params.target_date) parts.push(`日期 ${params.target_date}`);
      if (params.horizon_hours) parts.push(`步长 ${params.horizon_hours}h`);
      if (Array.isArray(params.deltas) && params.deltas.length) {
        parts.push(`阈值 ${params.deltas.map((d) => `${d >= 0 ? '+' : ''}${d}°C`).join(' vs ')}`);
      }
      if (params.include_shutdown) parts.push('含关闭全部空调');
      if (params.sim_window) parts.push(`窗口 ${params.sim_window}`);
      if (params.table_id) parts.push(`表格 ${params.table_id}`);
      return parts.length ? parts.join(' · ') : '默认参数';
    }
    function triggerTableUpload() {
      if (tableFileInput.value) {
        tableFileInput.value.value = '';
        tableFileInput.value.click();
      }
    }
    async function onUploadTableFile(event) {
      const file = event && event.target && event.target.files && event.target.files[0];
      if (!file) return;
      if (file.size > 5 * 1024 * 1024) {
        showError('表格文件超过 5 MB 上限，请截取片段后重试。');
        return;
      }
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const content = String(reader.result || '');
          const resp = await fetch('/api/agent/upload_table', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name, content }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || resp.statusText);
          uploadedTable.value = data;
          if (!agentInput.value.trim()) {
            agentInput.value = `分析已上传的负荷表格 ${data.filename}，指出峰谷规律、异常尖峰并提出削峰调度建议`;
          }
        } catch (err) {
          showError(`表格解析失败：${err.message}`);
        }
      };
      reader.onerror = () => showError('读取本地文件失败，请确认文件为 UTF-8/GBK CSV 文本。');
      reader.readAsText(file);
    }
    function clearUploadedTable() {
      uploadedTable.value = null;
    }
    function exportAnalysisReport(msg) {
      if (!msg || !msg.reportMarkdown) return;
      const blob = new Blob([msg.reportMarkdown], { type: 'text/markdown;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `urban-pulse-report-${new Date().toISOString().slice(0, 10)}.md`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    }
    function renderAgentCharts() {
      if (tab.value !== 'chat' || assistantMode.value !== 'agent') return;
      const session = activeAgentSession.value;
      if (!session || !Array.isArray(session.messages)) return;
      session.messages.forEach((msg, msgIdx) => {
        if (msg.role !== 'assistant' || !Array.isArray(msg.charts)) return;
        msg.charts.forEach((spec, chartIdx) => {
          const domId = agentChartDomId(session.id, msgIdx, chartIdx);
          const g = getChart(domId);
          if (!g) return;
          if (spec.chart_type === 'graph') {
            g.setOption({
              backgroundColor: 'transparent',
              tooltip: {
                trigger: 'item',
                backgroundColor: '#ffffff',
                borderColor: '#dfd6d6',
                textStyle: { color: '#231d1e', fontSize: 12 },
                formatter: (p) => {
                  if (p.dataType === 'edge') return escapeHtml(p.data.value || '关联');
                  return `<b>${escapeHtml(p.data.name || '')}</b><br/>${escapeHtml(p.data.value || '')}`;
                },
              },
              legend: [{
                top: 0,
                textStyle: { color: C.dim, fontSize: 11 },
                data: (spec.categories || []).map((c) => c.name),
              }],
              series: [{
                type: 'graph',
                layout: 'force',
                roam: true,
                draggable: true,
                top: 34,
                data: spec.nodes || [],
                links: spec.links || [],
                categories: spec.categories || [],
                label: { show: true, position: 'right', fontSize: 11, color: '#231d1e' },
                edgeLabel: { show: false },
                force: { repulsion: 260, edgeLength: [70, 130], gravity: 0.08 },
                lineStyle: { color: '#9c8e8c', width: 1.4, curveness: 0.14 },
                edgeSymbol: ['none', 'arrow'],
                edgeSymbolSize: [4, 7],
                emphasis: { focus: 'adjacency', lineStyle: { width: 2.2, color: '#c00000' } },
              }],
            }, true);
            syncChartSize(g);
            return;
          }
          const isBar = spec.chart_type === 'bar';
          const seriesList = (spec.series || []).map((s) => {
            if (isBar || s.type === 'bar') {
              const barData = Array.isArray(s.colors)
                ? s.data.map((val, idx) => ({ value: val, itemStyle: { color: s.colors[idx] || s.color || '#8a6b52' } }))
                : s.data;
              return {
                name: s.name,
                type: 'bar',
                data: barData,
                barMaxWidth: 26,
                itemStyle: Array.isArray(s.colors) ? undefined : { color: s.color || '#c00000', borderRadius: [3, 3, 0, 0] },
              };
            }
            const lineOpt = {
              name: s.name,
              type: 'line',
              data: s.data,
              symbol: 'none',
              smooth: true,
              color: s.color || '#c00000',
              lineStyle: { width: s.dashed ? 1.4 : 2, type: s.dashed ? 'dashed' : 'solid' },
            };
            if (spec.mark_x && s.name === (spec.series[0] && spec.series[0].name)) {
              const xIdx = (spec.x || []).indexOf(spec.mark_x);
              if (xIdx >= 0 && s.data[xIdx] !== undefined) {
                lineOpt.markPoint = {
                  data: [{ name: '峰值', coord: [spec.mark_x, s.data[xIdx]], value: spec.mark_label || String(s.data[xIdx]) }],
                  symbolSize: 38,
                  itemStyle: { color: '#c00000' },
                  label: { fontSize: 10 },
                };
              }
            }
            return lineOpt;
          });
          g.setOption({
            ...baseOpt(),
            legend: { top: 0, textStyle: { color: C.dim, fontSize: 11 } },
            grid: { left: 52, right: 18, top: 34, bottom: 38 },
            xAxis: {
              type: 'category',
              data: spec.x || [],
              axisLine: { lineStyle: { color: '#cfc5c4' } },
              axisLabel: { color: C.dim, fontSize: 10, rotate: (spec.x || []).length > 10 ? 22 : 0 },
            },
            yAxis: {
              type: 'value',
              name: spec.y_name || 'MW',
              nameTextStyle: { color: C.dim, fontSize: 10 },
              splitLine: { lineStyle: { color: '#f3eeee' } },
              axisLabel: { color: C.dim, fontSize: 10 },
            },
            series: seriesList,
          }, true);
          syncChartSize(g);
        });
      });
    }
    function toggleAgentStep(id) {
      const step = agentRun.value.find((s) => s.id === id);
      if (!step || step.status === 'running') return;
      expandedAgentStep.value = expandedAgentStep.value === id ? null : id;
    }
    function renameAgentSession(session = contextAgentSession.value) {
      closeAgentSessionMenu();
      if (!session) return;
      const title = window.prompt('重命名会话', session.title || '');
      if (title === null) return;
      const cleaned = title.trim();
      if (!cleaned) {
        showError('会话名称不能为空。');
        return;
      }
      session.title = cleaned.slice(0, 40);
      session.updatedAt = Date.now();
      persistAgentSessions();
    }
    function deleteAgentSession(session = contextAgentSession.value) {
      closeAgentSessionMenu();
      if (!session) return;
      if (agentBusy.value && session.id === activeAgentSessionId.value) {
        showError('当前会话仍有任务在运行，请等待完成后再删除。');
        return;
      }
      if (!window.confirm(`删除会话「${session.title}」？该操作无法撤销。`)) return;

      const removedIndex = agentSessions.value.findIndex((item) => item.id === session.id);
      if (removedIndex < 0) return;
      const deletingActive = session.id === activeAgentSessionId.value;
      agentSessions.value.splice(removedIndex, 1);

      // 最后一条被删除时立即补一个空会话。
      if (!agentSessions.value.length) agentSessions.value.push(makeAgentSession());
      if (deletingActive) {
        const nextIndex = Math.min(removedIndex, agentSessions.value.length - 1);
        const nextSession = agentSessions.value[nextIndex];
        activeAgentSessionId.value = nextSession.id;
        agentRun.value = nextSession.plan || [];
        scrollAgent();
      }
      persistAgentSessions();
    }
    function sessionStamp(session) {
      const date = new Date(session.updatedAt || Date.now());
      return new Intl.DateTimeFormat('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false }).format(date);
    }

    // ---------- 工具 ----------
    const api = async (url) => {
      const r = await fetch(url);
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      return r.json();
    };
    const showError = (message) => {
      toast.value = message || '服务暂时不可用，请稍后重试。';
      window.setTimeout(() => { toast.value = ''; }, 5000);
    };
    const getChart = (id) => {
      const el = document.getElementById(id);
      if (!el) return null;
      if (charts[id] && charts[id].getDom() !== el) {
        charts[id].dispose();
        delete charts[id];
      }
      if (!charts[id]) charts[id] = echarts.init(el);
      return charts[id];
    };
    const syncChartSize = (g) => {
      if (!g) return;
      g.resize();
      window.requestAnimationFrame(() => {
        if (g && !g.isDisposed()) g.resize();
      });
    };
    const baseOpt = (title) => ({
      backgroundColor: 'transparent',
      textStyle: { color: C.dim, fontFamily: '-apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif' },
      title: title ? { text: title, left: 8, top: 4, textStyle: { color: C.text, fontSize: 13 } } : undefined,
      tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#dfd6d6',
        textStyle: { color: '#231d1e', fontSize: 12 }, extraCssText: 'box-shadow:0 4px 16px rgba(35,29,30,0.08);border-radius:6px;padding:8px 12px' },
    });

    function makeBand(lo, hi, base) {
      // 堆叠区间带：lo 底层，hi 显示 lo..hi 之差
      // null 表示该时刻无区间，不能让 null - null 被 JS 隐式转换为 0。
      const delta = lo.map((v, i) => (
        v === null || v === undefined || hi[i] === null || hi[i] === undefined
          ? null
          : Number((hi[i] - lo[i]).toFixed(1))
      ));
      return [
        { name: '下限', type: 'line', stack: 'band', data: lo, lineStyle: { opacity: 0 },
          symbol: 'none', tooltip: { show: false }, emphasis: { disabled: true } },
        { name: '校准区间', type: 'line', stack: 'band', data: delta, color: 'rgba(192,0,0,0.38)',
          lineStyle: { opacity: 0 }, symbol: 'none',
          areaStyle: { color: 'rgba(192,0,0,0.14)' }, tooltip: { valueFormatter: formatMw } },
      ];
    }

    // ---------- 总览 ----------
    async function loadMetrics() {
      try {
        const r = await api('/api/metrics');
        const m = r.metrics;
        metricList.value = [
          { key: 'mape', label: m.mape.label, value: m.mape.value, unit: m.mape.unit, desc: m.mape.desc },
          { key: 'coverage', label: m.coverage.label, prefix: m.coverage.prefix, value: m.coverage.value, unit: m.coverage.unit, desc: m.coverage.desc },
          { key: 'corr', label: m.corr.label, value: m.corr.value, unit: '', desc: m.corr.desc },
          { key: 'saving', label: m.saving.label, value: m.saving.value, unit: m.saving.unit, desc: m.saving.desc },
        ];
        deployedInfo.value = r.deployed;
        systemFacts.value = r.facts;
        const byWindow = {};
        (r.scorecard || []).forEach((row) => {
          if (!byWindow[row.window]) byWindow[row.window] = { window: row.window };
          const key = row.set === '演化DT' ? 'evolving' : 'baseline';
          byWindow[row.window][key] = Number(row.mape).toFixed(3);
          if (row.set === '演化DT') {
            byWindow[row.window].mae = Number(row.mae).toFixed(1);
            byWindow[row.window].rmse = Number(row.rmse).toFixed(1);
          }
        });
        finalScorecard.value = ['2018H2', '2019H1', '2019H2', '2020H1']
          .map((window) => byWindow[window]).filter(Boolean);
        const evolvingRows = (r.scorecard || []).filter((row) => row.set === '演化DT');
        const baselineRows = (r.scorecard || []).filter((row) => row.set === '无DT');
        if (evolvingRows.length && baselineRows.length) {
          const meanOf = (rows, field) => rows.reduce((sum, row) => sum + Number(row[field]), 0) / rows.length;
          finalScorecardSummary.value = {
            baseline: meanOf(baselineRows, 'mape').toFixed(3),
            evolving: meanOf(evolvingRows, 'mape').toFixed(3),
            mae: meanOf(evolvingRows, 'mae').toFixed(1),
            rmse: meanOf(evolvingRows, 'rmse').toFixed(1),
          };
        }
      } catch (e) { showError(`总览指标加载失败：${e.message}`); }
    }
    function drawArch() {
      const g = getChart('archChart');
      if (!g || !systemFacts.value) return;
      const model = systemFacts.value.model;
      // 褐红科技工程框图：底纹坐标网格 + 统一白底红字/褐红边框模块 + 放大留白 + 正交信号连线。
      const width = Math.max(g.getWidth(), 320);
      const height = Math.max(g.getHeight(), 290);
      const scale = Math.min(1.05, Math.max(0.62, width / 880));
      const nodeWidth = Math.min(Math.round(274 * scale), Math.floor(width * 0.41));
      const nodeHeight = Math.min(Math.round(64 * scale), Math.floor(height * 0.175));
      const fontSize = Math.max(11, Math.round(14 * scale));
      const detailSize = Math.max(10, Math.round(11.5 * scale));
      const centerX = width / 2;
      const leftX = Math.max(nodeWidth / 2 + 16, Math.round(width * 0.20));
      const rightX = Math.min(width - nodeWidth / 2 - 16, Math.round(width * 0.80));
      const topY = Math.max(nodeHeight / 2 + 12, Math.round(height * 0.12));
      const branchY = Math.round(height * 0.37);
      const calibrateY = Math.round(height * 0.64);
      const outputY = Math.min(height - nodeHeight / 2 - 12, Math.round(height * 0.89));
      const neutralEdge = '#8c7d7b';
      const accentEdge = '#c00000';
      const gap = 5;

      const gridLines = [];
      for (let gx = 18; gx < width; gx += 36) {
        gridLines.push({ type: 'line', silent: true, z: 0, shape: { x1: gx, y1: 0, x2: gx, y2: height }, style: { stroke: '#f0eaea', lineWidth: 1 } });
      }
      for (let gy = 18; gy < height; gy += 36) {
        gridLines.push({ type: 'line', silent: true, z: 0, shape: { x1: 0, y1: gy, x2: width, y2: gy }, style: { stroke: '#f0eaea', lineWidth: 1 } });
      }

      const node = (name, x, y, tone, extra) => {
        const isCore = tone === 'core';
        const barColor = tone === 'twin' ? '#8a6b52' : '#b81414';
        const children = [
          {
            type: 'rect',
            shape: { x: -nodeWidth / 2, y: -nodeHeight / 2, width: nodeWidth, height: nodeHeight, r: 8 },
            style: {
              fill: '#ffffff',
              stroke: isCore ? '#c99696' : '#dfd6d6',
              lineWidth: isCore ? 1.5 : 1,
            },
          },
        ];
        if (isCore) {
          children.push({
            type: 'rect',
            shape: { x: -nodeWidth / 2 + 12, y: -nodeHeight / 2, width: nodeWidth - 24, height: 3, r: 1.5 },
            style: { fill: '#c00000' },
          });
        } else {
          children.push(
            {
              type: 'rect',
              shape: { x: -nodeWidth / 2, y: -nodeHeight / 2 + 7, width: 4, height: nodeHeight - 14, r: 2 },
              style: { fill: barColor },
            },
            {
              type: 'circle',
              shape: { cx: nodeWidth / 2 - 12, cy: -nodeHeight / 2 + 12, r: 3 },
              style: { fill: tone === 'twin' ? '#8a6b52' : '#c00000' },
            },
          );
        }
        children.push({
          type: 'text',
          style: {
            x: 0, y: isCore ? 2 : 0, text: `{title|${name}}\n{detail|${extra}}`,
            textAlign: 'center', textVerticalAlign: 'middle',
            rich: {
              title: { fill: isCore ? '#b81414' : '#231d1e', fontSize, fontWeight: 700, lineHeight: fontSize + 8 },
              detail: { fill: '#6e6260', fontSize: detailSize, fontWeight: 400, lineHeight: detailSize + 7 },
            },
          },
        });
        return { type: 'group', x, y, silent: true, z: 3, children };
      };
      const polyArrow = (points, color = neutralEdge) => {
        const [x1, y1] = points[points.length - 2];
        const [x2, y2] = points[points.length - 1];
        const angle = Math.atan2(y2 - y1, x2 - x1);
        const arrowLength = Math.max(6, Math.round(8 * scale));
        const arrowWidth = Math.max(3, Math.round(4 * scale));
        const bx = x2 - Math.cos(angle) * arrowLength;
        const by = y2 - Math.sin(angle) * arrowLength;
        const linePoints = [...points.slice(0, -1), [bx, by]];
        return [
          { type: 'polyline', silent: true, z: 1, shape: { points: linePoints }, style: { stroke: color, lineWidth: 1.5, fill: 'none' } },
          { type: 'polygon', silent: true, z: 2, shape: { points: [
            [x2, y2],
            [bx + Math.sin(angle) * arrowWidth, by - Math.cos(angle) * arrowWidth],
            [bx - Math.sin(angle) * arrowWidth, by + Math.cos(angle) * arrowWidth],
          ] }, style: { fill: color } },
        ];
      };

      const pillWidth = Math.round(118 * scale);
      const pillHeight = Math.round(24 * scale);
      const graphics = [
        ...gridLines,
        ...polyArrow([[centerX - nodeWidth / 2 - gap, topY], [leftX, topY], [leftX, branchY - nodeHeight / 2 - gap]]),
        ...polyArrow([[centerX + nodeWidth / 2 + gap, topY], [rightX, topY], [rightX, branchY - nodeHeight / 2 - gap]]),
        ...polyArrow([[leftX + nodeWidth / 2 + gap, branchY], [rightX - nodeWidth / 2 - gap, branchY]], accentEdge),
        ...polyArrow([[rightX, branchY + nodeHeight / 2 + gap], [rightX, calibrateY - nodeHeight / 2 - gap]]),
        ...polyArrow([[leftX, branchY + nodeHeight / 2 + gap], [leftX, outputY], [centerX - nodeWidth / 2 - gap, outputY]]),
        ...polyArrow([[rightX, calibrateY + nodeHeight / 2 + gap], [rightX, outputY], [centerX + nodeWidth / 2 + gap, outputY]]),
        {
          type: 'group', x: centerX, y: branchY - 19, silent: true, z: 4,
          children: [
            {
              type: 'rect',
              shape: { x: -pillWidth / 2, y: -pillHeight / 2, width: pillWidth, height: pillHeight, r: 12 },
              style: { fill: '#fdf3f3', stroke: '#e8bcbc', lineWidth: 1 },
            },
            {
              type: 'text',
              style: {
                x: 0, y: 0, text: 'dt24 特征融合',
                textAlign: 'center', textVerticalAlign: 'middle',
                fill: '#b81414', fontSize: detailSize, fontWeight: 600,
              },
            },
          ],
        },
        node('巴拿马能源数据', centerX, topY, 'core', 'CND 负荷 · ERA5 三城气象'),
        node('主动端 · 演化孪生', leftX, branchY, 'twin', `${model.cohorts} 类人群 × ${model.devices} 类设备`),
        node('被动端 · 分位数 LSTM', rightX, branchY, 'lstm', `${model.input_dim} 维输入 → ${model.quantiles.join(' / ')}`),
        node('校准预测区间', rightX, calibrateY, 'lstm', `独立 CQR / 滚动校准 · 单侧 ${deployedInfo.value ? deployedInfo.value.coverage : 91.75}%`),
        node('调度决策输出', centerX, outputY, 'core', '预测 · 解释 · 干预'),
      ];
      g.clear();
      g.setOption({ backgroundColor: 'transparent', graphic: graphics }, true);
    }

    // ---------- 负荷预测 ----------
    async function loadForecast(mode) {
      if (mode) fcMode.value = mode;
      fcLoading.value = true;
      fcError.value = '';
      try {
        const url = fcMode.value === 'next24'
          ? `/api/predict?mode=next24&hours=${fcHours.value}`
          : `/api/predict?mode=history&days=${fcDays.value}`;
        const r = await api(url);
        fcData.value = r;
        fcNote.value = r.note || '';
        await nextTick();
        drawForecast(r);
      } catch (e) {
        fcError.value = `预测服务异常：${e.message}`;
        showError(fcError.value);
      } finally { fcLoading.value = false; }
    }
    function toggleRawQuantiles() {
      fcShowRawQ.value = !fcShowRawQ.value;
      if (fcData.value) drawForecast(fcData.value);
    }
    function toggleYAxisScale() {
      fcAutoScale.value = !fcAutoScale.value;
      if (fcData.value) drawForecast(fcData.value);
    }
    function drawForecast(r) {
      const g = getChart('fcChart');
      if (!g) return;
      const isNext = r.mode === 'next24';
      const hist = r.history || { timestamps: [], load: [], dt_baseline: [] };
      const hLen = isNext ? hist.timestamps.length : 0;
      const fLen = r.timestamps.length;
      const nullsH = Array(hLen).fill(null);
      const nullsF = Array(fLen).fill(null);

      const cats = isNext ? [...hist.timestamps, ...r.timestamps] : r.timestamps;
      const actual = isNext ? [...hist.load, ...nullsF] : r.actual;
      const q50 = isNext ? [...nullsH, ...r.q50] : r.q50;
      const lo = isNext ? [...nullsH, ...r.lo] : r.lo;
      const hi = isNext ? [...nullsH, ...r.hi] : r.hi;
      const q10 = isNext ? [...nullsH, ...(r.q10 || [])] : (r.q10 || []);
      const q90 = isNext ? [...nullsH, ...(r.q90 || [])] : (r.q90 || []);
      const dtLine = isNext ? [...(hist.dt_baseline || nullsH), ...(r.dt_baseline || nullsF)] : [];

      const medianName = isNext ? '外推中位数' : '纠偏中位数';
      const q10Name = isNext ? '外推 q0.1' : '原始 q0.1';
      const q90Name = isNext ? '外推 q0.9' : '原始 q0.9';
      const peakIdx = isNext
        ? (hLen + r.q50.indexOf(Math.max(...r.q50)))
        : q50.indexOf(Math.max(...q50));
      const peakVal = q50[peakIdx];

      const legendData = ['实测负荷', '校准区间', medianName];
      if (isNext) legendData.push('演化孪生基线');
      if (fcShowRawQ.value && q10.length && q90.length) legendData.push(q10Name, q90Name);

      const series = [
        ...makeBand(lo, hi),
        { name: '实测负荷', type: 'line', data: actual, color: '#2d2526', symbol: 'circle',
          showSymbol: true, showAllSymbol: true, symbolSize: 12, itemStyle: { opacity: 0.01 },
          emphasis: { itemStyle: { opacity: 1 }, focus: 'series' },
          triggerLineEvent: true, cursor: 'pointer',
          lineStyle: { width: 1.5 }, tooltip: { valueFormatter: formatMw },
          markLine: isNext && hLen > 0 ? {
            symbol: 'none', silent: true,
            lineStyle: { color: '#8a6b52', width: 1.5, type: 'dashed' },
            label: { color: '#8a6b52', fontSize: 11, formatter: '数据截止 2020-06-27' },
            data: [{ xAxis: hLen - 1 }],
          } : undefined },
        { name: medianName, type: 'line', data: q50, color: '#c00000', symbol: 'circle',
          showSymbol: true, showAllSymbol: true, symbolSize: 12, itemStyle: { opacity: 0.01 },
          emphasis: { itemStyle: { opacity: 1 }, focus: 'series' },
          triggerLineEvent: true, cursor: 'pointer',
          lineStyle: { width: 2 }, tooltip: { valueFormatter: formatMw },
          markPoint: peakIdx >= 0 && peakVal !== null ? {
            data: [{ name: '峰值', coord: [cats[peakIdx], peakVal], value: Number(peakVal).toFixed(0) + ' MW',
              symbol: 'circle', symbolSize: 8, label: { show: true, position: 'top', color: '#c00000', fontSize: 11, formatter: '{c}' } }],
            itemStyle: { color: '#c00000', borderColor: '#ffffff', borderWidth: 2 },
          } : undefined },
      ];
      if (isNext) {
        series.push({
          name: '演化孪生基线', type: 'line', data: dtLine, color: '#8a6b52', symbol: 'none',
          lineStyle: { width: 1.6, type: 'dotted' }, tooltip: { valueFormatter: formatMw },
        });
      }
      if (fcShowRawQ.value && q10.length && q90.length) {
        series.push(
          { name: q10Name, type: 'line', data: q10, color: '#9e7b77', symbol: 'none',
            lineStyle: { width: 1, type: 'dashed' }, tooltip: { valueFormatter: formatMw } },
          { name: q90Name, type: 'line', data: q90, color: '#9e7b77', symbol: 'none',
            lineStyle: { width: 1, type: 'dashed' }, tooltip: { valueFormatter: formatMw } },
        );
      }

      const allVals = [
        ...actual, ...q50, ...lo, ...hi,
        ...(fcShowRawQ.value && q10.length && q90.length ? [...q10, ...q90] : []),
        ...(isNext ? dtLine : []),
      ].filter((v) => typeof v === 'number' && Number.isFinite(v));
      let yMin = 0;
      let yMax;
      if (fcAutoScale.value && allVals.length) {
        yMin = Math.max(0, Math.floor((Math.min(...allVals) - 40) / 50) * 50);
        yMax = Math.ceil((Math.max(...allVals) + 60) / 50) * 50;
      }

      g.setOption({
        ...baseOpt(),
        legend: { top: 0, textStyle: { color: C.dim }, data: legendData },
        grid: { left: 66, right: 24, top: 44, bottom: 48 },
        xAxis: { type: 'category', data: cats, name: '时间（UTC-05:00）', nameLocation: 'middle', nameGap: 34,
          axisLine: { lineStyle: { color: '#cfc5c4' } }, axisTick: { show: false },
          axisLabel: { color: C.dim, formatter: (value) => value.slice(5, 16), hideOverlap: true } },
        yAxis: { type: 'value', name: '负荷（MW）', nameTextStyle: { color: C.dim },
          min: yMin, max: yMax,
          splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
        dataZoom: [{ type: 'inside', start: 0, end: 100 }],
        series,
      }, true);
      // 实测线、预测线上的任意数据点，以及峰值标记，均可触发跨页联动。
      g.off('click');
      g.on('click', (params) => {
        const isPeak = params.componentType === 'markPoint' && params.name === '峰值';
        const isCurvePoint = params.componentType === 'series' &&
          params.seriesType === 'line' && Number.isInteger(params.dataIndex);
        if (!isPeak && !isCurvePoint) return;
        const index = isPeak ? peakIdx : params.dataIndex;
        if (cats[index]) goDtFromForecast(cats[index]);
      });
      syncChartSize(g);
    }
    async function goDtFromForecast(name) {
      if (typeof name !== 'string' || !/^\d{4}-\d{2}-\d{2}/.test(name)) return;
      const inFutureWindow = fcMode.value === 'next24' && fcData.value &&
        Array.isArray(fcData.value.timestamps) && fcData.value.timestamps.includes(name);
      if (inFutureWindow) {
        await loadDt('next24');
        dtMarkTime.value = dtData.value && dtData.value.timestamps.includes(name) ? name : null;
        if (!dtMarkTime.value) showError(`已切换至未来 24h 孪生视图（所选时刻 ${name.slice(5, 16)} 超出 24h 分解范围）`);
      } else {
        dtDate.value = name.slice(0, 10);
        await loadDt('date', dtDate.value);
        dtMarkTime.value = name;              // 重设定位时刻（loadDt 已清除旧标记）
      }
      tab.value = 'dt';                     // 切到孪生页
      await nextTick();
      if (dtData.value) { drawDt(dtData.value); drawDev(dtData.value, dtSelCohort.value); }
    }

    // ---------- 数字孪生 ----------
    async function loadDt(mode, date) {
      if (mode) dtMode.value = mode;
      if (date) dtDate.value = date;
      dtMarkTime.value = null; // 手动/常规加载清除联动定位标记
      dtLoading.value = true;
      try {
        const url = dtMode.value === 'next24'
          ? '/api/dt?mode=next24'
          : `/api/dt?mode=date&date=${dtDate.value}`;
        const r = await api(url);
        dtData.value = r;
        if (!dtSelCohort.value || !r.cohorts.includes(dtSelCohort.value)) {
          dtSelCohort.value = r.peak_cohort;
        }
        await nextTick();
        drawDt(r);
        drawDev(r, dtSelCohort.value);
      } catch (e) { showError(`数字孪生加载失败：${e.message}`); }
      finally { dtLoading.value = false; }
    }
    function drawDt(r) {
      const g = getChart('dtChart');
      if (!g) return;
      const series = r.cohorts.map((c) => ({
        name: c, type: 'line', stack: 'total', symbol: 'none', smooth: true,
        data: r.cohort_series[c], color: COHORT_COLORS[c],
        areaStyle: { opacity: 0.85 }, lineStyle: { width: 0.6 }, tooltip: { valueFormatter: formatMw },
      }));
      // 预测页点击联动：在该时刻画一条峰值定位虚线
      const markIdx = dtMarkTime.value ? r.timestamps.indexOf(dtMarkTime.value) : -1;
      if (markIdx >= 0 && series.length) {
        series[0] = Object.assign({}, series[0], {
          markLine: {
            symbol: 'none', silent: true,
            lineStyle: { color: '#c00000', width: 2, type: 'solid' },
            label: { color: '#c00000', fontSize: 11, formatter: '峰值时刻 ' + dtMarkTime.value.slice(11, 16) },
            data: [{ xAxis: markIdx }],
          },
        });
      }
      g.setOption({
        ...baseOpt(),
        legend: { top: 0, textStyle: { color: C.dim }, data: r.cohorts },
        grid: { left: 58, right: 24, top: 44, bottom: 46 },
        xAxis: { type: 'category', data: r.timestamps.map((t) => t.slice(5, 16)),
          axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim } },
        yAxis: { type: 'value', name: 'MW', nameTextStyle: { color: C.dim },
          splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
        series,
      }, true);
      g.off('click');
      g.on('click', (p) => { if (p.seriesName && r.cohorts.includes(p.seriesName)) selCohort(p.seriesName); });
      syncChartSize(g);
    }
    function selCohort(c) {
      dtSelCohort.value = c;
      if (dtData.value) drawDev(dtData.value, c);
    }
    function drawDev(r, cohort) {
      const g = getChart('devChart');
      if (!g) return;
      const bd = r.breakdown[cohort];
      const series = r.devices.map((d) => ({
        name: d, type: 'line', stack: 'dev', symbol: 'none', smooth: true,
        data: bd[d], color: DEVICE_COLORS[d],
        areaStyle: { opacity: 0.8 }, lineStyle: { width: 0.5 }, tooltip: { valueFormatter: formatMw },
      }));
      g.setOption({
        ...baseOpt(),
        legend: { top: 4, textStyle: { color: C.dim, fontSize: 11 }, data: r.devices, type: 'scroll' },
        grid: { left: 58, right: 24, top: 64, bottom: 36 },
        xAxis: { type: 'category', data: r.timestamps.map((t) => t.slice(5, 16)),
          axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim } },
        yAxis: { type: 'value', name: 'MW', nameGap: 14, nameTextStyle: { color: C.dim },
          splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
        series,
      }, true);
      syncChartSize(g);
    }

    // ---------- 干预模拟 ----------
    async function loadSim(delta, win) {
      if (delta !== undefined) simDelta.value = String(delta);
      if (win) simWin.value = win;
      simLoading.value = true;
      try {
        const d = parseFloat(simDelta.value);
        const r = await api(`/api/simulate?delta=${d}&window=${simWin.value}&kind=cool`);
        simData.value = r;
        await nextTick();
        drawSim(r);
        drawProf(r);
        drawShare(r);
      } catch (e) { showError(`策略模拟失败：${e.message}`); }
      finally { simLoading.value = false; }
    }
    function onSimInput() {
      clearTimeout(simTimer);
      simTimer = setTimeout(() => loadSim(), 130);
    }
    function drawSim(r) {
      const g = getChart('simChart');
      if (!g) return;
      g.setOption({
        ...baseOpt(),
        legend: { top: 0, textStyle: { color: C.dim }, data: ['原基线', '调整后', '节能量'] },
        grid: { left: 58, right: 58, top: 40, bottom: 44 },
        xAxis: { type: 'category', data: r.series.timestamps.map((t) => String(t).replace('T', ' ').slice(5, 16)),
          axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim } },
        yAxis: [
          { type: 'value', name: '负荷 MW', nameTextStyle: { color: C.dim },
            splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
          { type: 'value', name: '节能 MW', nameTextStyle: { color: C.green }, axisLabel: { color: C.green },
            splitLine: { show: false } },
        ],
        series: [
          { name: '原基线', type: 'line', z: 3, data: r.series.baseline, color: '#2d2526', symbol: 'none',
            lineStyle: { width: 2 }, tooltip: { valueFormatter: formatMw } },
          { name: '调整后', type: 'line', z: 4, data: r.series.modified, color: C.red, symbol: 'none',
            lineStyle: { width: 1.8, type: [5, 3] }, tooltip: { valueFormatter: formatMw } },
          { name: '节能量', type: 'bar', z: 1, yAxisIndex: 1, data: r.series.savings, color: 'rgba(138,107,82,0.36)',
            barWidth: '45%', tooltip: { valueFormatter: formatMw } },
        ],
      }, true);
      syncChartSize(g);
    }
    function drawProf(r) {
      const g = getChart('profChart');
      if (!g) return;
      g.setOption({
        ...baseOpt(),
        grid: { left: 50, right: 20, top: 30, bottom: 34 },
        xAxis: { type: 'category', data: r.profile.map((p) => p.hour + '时'),
          axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim, interval: 3 } },
        yAxis: { type: 'value', name: 'MW', nameTextStyle: { color: C.dim },
          splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
        series: [{
          type: 'bar',
          data: r.profile.map((p) => ({
            value: p.savings,
            itemStyle: {
              color: p.savings < 0 ? '#b81414' : '#8a6b52',
              borderRadius: p.savings < 0 ? [0, 0, 3, 3] : [3, 3, 0, 0],
            },
          })),
          tooltip: { valueFormatter: formatMwPrecise },
        }],
      }, true);
      syncChartSize(g);
    }
    function drawShare(r) {
      const g = getChart('shareChart');
      if (!g) return;
      const names = Object.keys(r.cohort_share);
      g.setOption({
        ...baseOpt(),
        grid: { left: 70, right: 30, top: 30, bottom: 30 },
        xAxis: { type: 'value', name: '%', nameTextStyle: { color: C.dim },
          splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
        yAxis: { type: 'category', data: names, axisLine: { lineStyle: { color: '#cfc5c4' } },
          axisLabel: { color: C.dim } },
        series: [{
          type: 'bar', data: names.map((n) => ({ value: r.cohort_share[n], itemStyle: { color: COHORT_COLORS[n] } })),
          barWidth: 16, tooltip: { valueFormatter: formatPercent },
          label: { show: true, position: 'right', formatter: (p) => formatPercent(p.value), color: C.dim },
        }],
      }, true);
      syncChartSize(g);
    }

    // ---------- 负荷变化期历史回放 ----------
    async function loadReplay(preset, customDate) {
      if (preset) replayPreset.value = preset;
      if (customDate) replayDate.value = customDate;
      replayLoading.value = true;
      try {
        const url = replayPreset.value === 'custom'
          ? `/api/replay?preset=custom&start_date=${encodeURIComponent(replayDate.value)}&end_date=${encodeURIComponent(replayDate.value)}`
          : `/api/replay?preset=${encodeURIComponent(replayPreset.value)}`;
        const r = await api(url);
        replayData.value = r;
        await nextTick();
        drawReplayMain();
        drawReplaySub();
      } catch (e) {
        showError(`变化期回放加载失败：${e.message}`);
      } finally {
        replayLoading.value = false;
      }
    }
    async function switchReplayView(view) {
      replayView.value = view;
      if (view === 'reserve' && replayPreset.value === 'peak') {
        await loadReplay('reserve');
      } else if (view === 'peak' && replayPreset.value === 'reserve') {
        await loadReplay('peak');
      } else if (replayData.value) {
        await nextTick();
        drawReplayMain();
        drawReplaySub();
      } else {
        await loadReplay();
      }
    }
    function selectReplayDate(d) {
      if (!d) return;
      loadReplay('custom', d);
    }
    function makeReplayBand({ name, lo, hi, stackId, areaColor, lineColor, lineType, lineWidth, showLowerLine = false, z = 1 }) {
      const delta = lo.map((v, i) => (
        v === null || v === undefined || hi[i] === null || hi[i] === undefined
          ? null
          : Number(Math.max(0, hi[i] - lo[i]).toFixed(1))
      ));
      const replayLayers = [
        {
          name: `${name}__base`,
          type: 'line',
          stack: stackId,
          data: lo,
          lineStyle: { opacity: 0 },
          symbol: 'none',
          silent: true,
          tooltip: { show: false },
          emphasis: { disabled: true },
        },
        {
          name,
          type: 'line',
          stack: stackId,
          data: delta,
          color: lineColor,
          lineStyle: { opacity: 0 },
          symbol: 'none',
          areaStyle: { color: areaColor },
          z,
          silent: true,
          tooltip: { show: false },
          emphasis: { disabled: true },
        },
      ];
      if (showLowerLine) {
        replayLayers.push({
          name,
          type: 'line',
          data: lo,
          color: lineColor,
          symbol: 'none',
          z: z + 1,
          lineStyle: { width: 1, type: 'dotted', opacity: 0.6 },
          silent: true,
          tooltip: { show: false },
          emphasis: { disabled: true },
        });
      }
      replayLayers.push({
        name,
        type: 'line',
        data: hi,
        color: lineColor,
        symbol: 'none',
        z: z + 2,
        lineStyle: { width: lineWidth || 1.5, type: lineType || [4, 3] },
        tooltip: { valueFormatter: formatMw },
      });
      return replayLayers;
    }

    function drawReplayMain() {
      const r = replayData.value;
      const g = getChart('replayMainChart');
      if (!r || !g) return;
      const rows = r.hourly || [];
      const ts = rows.map((item) => item.datetime.slice(5, 16));
      const actualArr = rows.map((x) => x.actual_mw);
      const noTwinArr = rows.map((x) => x.no_twin_mw);
      const calArr = rows.map((x) => x.peak20_mw);
      const upperArr = rows.map((x) => x.calibrated_upper_mw);
      const centralLoArr = rows.map((x) => x.central_lower_mw);
      const centralHiArr = rows.map((x) => x.central_upper_mw);
      const rawQ10Arr = rows.map((x) => x.q10_raw_mw);
      const rawQ90Arr = rows.map((x) => x.q90_raw_mw);
      const aSupplyArr = rows.map((x) => x.A_supply_mw);
      const bSupplyArr = rows.map((x) => x.B_supply_mw);
      const cSupplyArr = rows.map((x) => x.C_supply_mw);

      let series = [];
      let legendData = [];
      const visibleArrays = [actualArr];

      if (replayView.value === 'peak') {
        legendData = ['实测负荷', '无孪生预测', '数字孪生校准'];
        visibleArrays.push(noTwinArr, calArr);
        if (replayShowBand.value) {
          legendData.push('校准双侧区间');
          visibleArrays.push(centralLoArr, centralHiArr);
          series.push(...makeReplayBand({
            name: '校准双侧区间',
            lo: centralLoArr,
            hi: centralHiArr,
            stackId: 'rp_band',
            areaColor: 'rgba(192,0,0,0.12)',
            lineColor: '#b81414',
            lineType: 'dashed',
            lineWidth: 1.3,
            showLowerLine: true,
            z: 1,
          }));
        }
        if (replayShowUpper.value) {
          legendData.push('校准单侧上界 U');
          visibleArrays.push(upperArr);
          series.push(...makeReplayBand({
            name: '校准单侧上界 U',
            lo: calArr,
            hi: upperArr,
            stackId: 'rp_upper',
            areaColor: 'rgba(192,0,0,0.14)',
            lineColor: C.red,
            lineType: [4, 3],
            lineWidth: 1.5,
            z: 2,
          }));
        }
        if (replayShowRawQ90.value) {
          legendData.push('原生 q90');
          visibleArrays.push(rawQ10Arr, rawQ90Arr);
          series.push(...makeReplayBand({
            name: '原生 q90',
            lo: rawQ10Arr,
            hi: rawQ90Arr,
            stackId: 'rp_rawq90',
            areaColor: 'rgba(110,117,106,0.15)',
            lineColor: '#6e756a',
            lineType: 'dashed',
            lineWidth: 1.3,
            showLowerLine: true,
            z: 1,
          }));
        }
        series.push(
          { name: '无孪生预测', type: 'line', symbol: 'none', z: 3, data: noTwinArr, color: '#8f8583', lineStyle: { width: 1.6, type: 'dashed' }, tooltip: { valueFormatter: formatMw } },
          { name: '数字孪生校准', type: 'line', symbol: 'none', z: 5, data: calArr, color: C.red, lineStyle: { width: 2.3 }, tooltip: { valueFormatter: formatMw } },
          { name: '实测负荷', type: 'line', symbol: 'none', z: 6, data: actualArr, color: '#231d1e', lineStyle: { width: 2.1 }, tooltip: { valueFormatter: formatMw } },
        );
      } else {
        legendData = ['实测负荷', '数字孪生校准覆盖区间', '孪生校准＋均匀备用', '无孪生＋均匀备用'];
        visibleArrays.push(calArr, cSupplyArr, bSupplyArr, aSupplyArr);
        series = [
          ...makeReplayBand({
            name: '数字孪生校准覆盖区间',
            lo: calArr,
            hi: cSupplyArr,
            stackId: 'rp_reserve_cov',
            areaColor: 'rgba(192,0,0,0.16)',
            lineColor: C.red,
            lineType: 'solid',
            lineWidth: 2.3,
            showLowerLine: true,
            z: 2,
          }),
          { name: '无孪生＋均匀备用', type: 'line', symbol: 'none', z: 3, data: aSupplyArr, color: '#9b8e8c', lineStyle: { width: 1.4, type: 'dashed' }, tooltip: { valueFormatter: formatMw } },
          { name: '孪生校准＋均匀备用', type: 'line', symbol: 'none', z: 4, data: bSupplyArr, color: '#8a6b52', lineStyle: { width: 1.7, type: 'dotted' }, tooltip: { valueFormatter: formatMw } },
          { name: '实测负荷', type: 'line', symbol: 'none', z: 6, data: actualArr, color: '#231d1e', lineStyle: { width: 2.1 }, tooltip: { valueFormatter: formatMw } },
        ];
      }

      const allVals = visibleArrays
        .flat()
        .filter((v) => typeof v === 'number' && Number.isFinite(v));
      const yMin = allVals.length ? Math.max(0, Math.floor((Math.min(...allVals) - 25) / 25) * 25) : 0;
      const yMax = allVals.length ? Math.ceil((Math.max(...allVals) + 35) / 25) * 25 : undefined;

      const opt = baseOpt();
      opt.tooltip = {
        ...opt.tooltip,
        formatter: (params) => {
          const first = Array.isArray(params) ? params[0] : params;
          if (!first || !Number.isInteger(first.dataIndex)) return '';
          const row = rows[first.dataIndex];
          if (!row) return '';
          const dot = (c) => `<span style="display:inline-block;margin-right:6px;width:8px;height:8px;border-radius:50%;background:${c}"></span>`;
          const lines = [`<div style="font-weight:600;margin-bottom:4px">${escapeHtml(row.datetime)}</div>`];
          lines.push(`<div>${dot('#231d1e')}实测负荷：<b>${formatMw(row.actual_mw)}</b></div>`);
          if (replayView.value === 'peak') {
            lines.push(`<div>${dot(C.red)}数字孪生校准：<b>${formatMw(row.peak20_mw)}</b></div>`);
            lines.push(`<div>${dot('#8f8583')}无孪生预测：<b>${formatMw(row.no_twin_mw)}</b></div>`);
            if (replayShowUpper.value) {
              lines.push(`<div>${dot(C.red)}校准单侧上界 U：<b>${formatMw(row.peak20_mw)} ~ ${formatMw(row.calibrated_upper_mw)}</b></div>`);
            }
            if (replayShowBand.value) {
              lines.push(`<div>${dot('#b81414')}校准双侧区间：<b>${formatMw(row.central_lower_mw)} ~ ${formatMw(row.central_upper_mw)}</b></div>`);
            }
            if (replayShowRawQ90.value) {
              lines.push(`<div>${dot('#6e756a')}原生 q90 (q10~q90)：<b>${formatMw(row.q10_raw_mw)} ~ ${formatMw(row.q90_raw_mw)}</b></div>`);
            }
          } else {
            lines.push(`<div>${dot(C.red)}数字孪生校准覆盖区间：<b>${formatMw(row.peak20_mw)} ~ ${formatMw(row.C_supply_mw)}</b></div>`);
            lines.push(`<div>${dot('#8a6b52')}孪生校准＋均匀备用：<b>${formatMw(row.B_supply_mw)}</b></div>`);
            lines.push(`<div>${dot('#9b8e8c')}无孪生＋均匀备用：<b>${formatMw(row.A_supply_mw)}</b></div>`);
          }
          return lines.join('');
        },
      };

      g.setOption({
        ...opt,
        legend: { top: 0, textStyle: { color: C.dim, fontSize: 11 }, data: legendData, type: 'scroll' },
        grid: { left: 58, right: 24, top: 44, bottom: 44 },
        xAxis: { type: 'category', data: ts, axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim } },
        yAxis: {
          type: 'value',
          name: 'MW',
          min: yMin,
          max: yMax,
          nameTextStyle: { color: C.dim },
          splitLine: { lineStyle: { color: '#f3eeee' } },
          axisLabel: { color: C.dim },
        },
        series,
      }, true);
      syncChartSize(g);
    }
    function drawReplaySub() {
      const r = replayData.value;
      const g = getChart('replaySubChart');
      if (!r || !g) return;
      if (replayView.value === 'peak') {
        const pm = r.summary.point_metrics;
        const cats = ['日峰值大小 MAE', '实测峰时 MAE', '近峰 MAE'];
        g.setOption({
          ...baseOpt(),
          legend: { top: 0, textStyle: { color: C.dim, fontSize: 11 }, data: ['无孪生预测', '数字孪生校准'] },
          grid: { left: 48, right: 18, top: 40, bottom: 34 },
          xAxis: { type: 'category', data: cats, axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim, fontSize: 11 } },
          yAxis: { type: 'value', name: 'MW', nameTextStyle: { color: C.dim }, splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
          series: [
            { name: '无孪生预测', type: 'bar', color: '#9b8e8c', barMaxWidth: 30, data: [pm.no_twin_mw.peak_size_mae_mw, pm.no_twin_mw.true_peak_hour_mae_mw, pm.no_twin_mw.near_peak_mae_mw].map((v) => Number(v.toFixed(2))), tooltip: { valueFormatter: formatMwPrecise } },
            { name: '数字孪生校准', type: 'bar', color: C.red, barMaxWidth: 30, data: [pm.peak20_mw.peak_size_mae_mw, pm.peak20_mw.true_peak_hour_mae_mw, pm.peak20_mw.near_peak_mae_mw].map((v) => Number(v.toFixed(2))), tooltip: { valueFormatter: formatMwPrecise } },
          ],
        }, true);
      } else if (replayPreset.value === 'all') {
        const daily = r.daily || [];
        g.setOption({
          ...baseOpt(),
          legend: { top: 0, textStyle: { color: C.dim, fontSize: 11 }, data: ['孪生校准＋均匀备用', '孪生校准＋区间备用'] },
          grid: { left: 48, right: 18, top: 40, bottom: 34 },
          xAxis: { type: 'category', data: daily.map((d) => d.date.slice(5)), axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim, fontSize: 10 } },
          yAxis: { type: 'value', name: 'MWh', nameTextStyle: { color: C.dim }, splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
          series: [
            { name: '孪生校准＋均匀备用', type: 'bar', color: '#8a6b52', data: daily.map((d) => d.B_gap_mwh), tooltip: { valueFormatter: formatMwPrecise } },
            { name: '孪生校准＋区间备用', type: 'bar', color: C.red, data: daily.map((d) => d.C_gap_mwh), tooltip: { valueFormatter: formatMwPrecise } },
          ],
        }, true);
      } else {
        const rows = r.hourly || [];
        g.setOption({
          ...baseOpt(),
          legend: { top: 0, textStyle: { color: C.dim, fontSize: 11 }, data: ['均匀备用', '区间逐时备用'] },
          grid: { left: 48, right: 18, top: 40, bottom: 34 },
          xAxis: { type: 'category', data: rows.map((x) => x.datetime.slice(11, 16)), axisLine: { lineStyle: { color: '#cfc5c4' } }, axisLabel: { color: C.dim, fontSize: 10 } },
          yAxis: { type: 'value', name: 'MW', nameTextStyle: { color: C.dim }, splitLine: { lineStyle: { color: '#f3eeee' } }, axisLabel: { color: C.dim } },
          series: [
            { name: '均匀备用', type: 'line', symbol: 'none', color: '#8a6b52', lineStyle: { width: 1.8, type: 'dashed' }, data: rows.map((x) => x.uniform_reserve_mw), tooltip: { valueFormatter: formatMwPrecise } },
            { name: '区间逐时备用', type: 'bar', color: 'rgba(192,0,0,0.78)', data: rows.map((x) => x.interval_reserve_mw), tooltip: { valueFormatter: formatMwPrecise } },
          ],
        }, true);
      }
      syncChartSize(g);
    }

    // ---------- 聊天 ----------
    async function ask(q) {
      const text = (q || chatInput.value || '').trim();
      if (!text || chatBusy.value) return;
      chatInput.value = '';
      chatMsgs.value.push({ role: 'user', text });
      chatBusy.value = true;
      scrollChat();
      try {
        const r = await fetch('/api/chat', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text }),
        }).then((x) => x.json());
        const modeLabel = String(r.mode || '').startsWith('qwen')
          ? 'Qwen2.5-0.5B · 已接地校验' : '确定性事实回答';
        chatMsgs.value.push({
          role: 'assistant', text: r.reply,
          meta: `意图：${r.intent} · ${modeLabel} · ${r.model_status}`,
        });
      } catch (e) {
        chatMsgs.value.push({ role: 'assistant', text: '服务异常，请检查后端是否运行。', meta: 'error' });
      }
      chatBusy.value = false;
      scrollChat();
    }
    function clearLocalChat() {
      if (chatBusy.value || !chatMsgs.value.length) return;
      if (!window.confirm('清空本地小模型的当前对话？此操作不会修改项目数据。')) return;
      chatMsgs.value = [];
      chatInput.value = '';
      // 当前后端 /api/chat 无会话缓存；同时清理旧版本可能遗留的浏览器记录。
      localStorage.removeItem('zhiluan-local-chat');
      localStorage.removeItem('zhiluan-chat-messages');
    }
    function scrollChat() {
      nextTick(() => { if (chatBody.value) chatBody.value.scrollTop = chatBody.value.scrollHeight; });
    }
    function scrollAgent() {
      nextTick(() => { if (agentBody.value) agentBody.value.scrollTop = agentBody.value.scrollHeight; });
    }
    async function runAgent(q) {
      const text = (q || agentInput.value || '').trim();
      if (!text || agentBusy.value) return;
      let session = activeAgentSession.value;
      if (!session) {
        createAgentSession();
        session = activeAgentSession.value;
      }
      agentInput.value = '';
      if (!session.messages.length) session.title = text.length > 18 ? `${text.slice(0, 18)}…` : text;
      const priorHistory = session.messages.slice(-10).map((item) => ({
        role: item.role,
        content: item.text,
        sources: item.sources || [],
      }));
      session.messages.push({ role: 'user', text });
      session.updatedAt = Date.now();
      agentBusy.value = true;
      agentStreaming.value = false;
      expandedAgentStep.value = null;
      agentRun.value = [];
      scrollAgent();
      const applyFinalResult = (r, targetMsg) => {
        const reason = String(r.fallback_reason || '');
        const isNetworkFallback = /连接失败|HTTP|超时|未配置|鉴权失败|异常/.test(reason);
        const isOnline = r.planner_mode === 'agent-core' || r.planner_mode === 'deepseek-v4-flash';
        if (isOnline || (r.planner_mode === 'policy-guard')) {
          agentModelStatus.value = agentOnlineStatus.value || `${r.model || 'DeepSeek'} · 在线规划`;
        } else if (r.planner_mode === 'offline-fallback' && r.model_configured && isNetworkFallback) {
          agentModelStatus.value = 'DeepSeek 连接异常 · 已切离线兜底';
        }
        agentRun.value = r.plan || [];
        session.plan = agentRun.value;
        const engineLabel = isOnline
          ? `${r.model || 'DeepSeek'} · 通用智能体`
          : (r.planner_mode === 'policy-guard'
            ? '精准安全边界拦截'
            : (reason ? `离线安全兜底（${reason}）` : '离线安全兜底'));
        const metaText = (isOnline && !r.tools_used)
          ? `${r.model || 'DeepSeek'} 通用问答 · 直接回答`
          : `${engineLabel} · ${r.tools_used} 个工具 · ${r.status === 'needs_input' ? '等待补充参数' : (r.status === 'completed' ? '结论已核验' : '部分完成')}`;
        const finalPayload = {
          role: 'assistant',
          text: r.reply,
          sources: r.sources || [],
          guardrail: r.guardrail || '',
          semanticFrame: r.semantic_frame || null,
          provenances: r.provenances || [],
          charts: r.charts || [],
          reportMarkdown: r.report_markdown || null,
          meta: metaText,
        };
        if (targetMsg) {
          Object.assign(targetMsg, finalPayload);
        } else {
          session.messages.push(finalPayload);
        }
        nextTick(() => renderAgentCharts());
      };

      let streamMsg = null;
      const reqTableId = uploadedTable.value ? uploadedTable.value.table_id : null;
      try {
        const response = await fetch('/api/agent/stream', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text, session_id: session.id, history: priorHistory, table_id: reqTableId }),
        });
        if (!response.ok || !response.body) {
          const fallbackResp = await fetch('/api/agent', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text, session_id: session.id, history: priorHistory, table_id: reqTableId }),
          });
          const data = await fallbackResp.json();
          if (!fallbackResp.ok) throw new Error(data.detail || fallbackResp.statusText);
          applyFinalResult(data, null);
        } else {
          const reader = response.body.getReader();
          const decoder = new TextDecoder('utf-8');
          let buffer = '';
          let doneReceived = false;
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const blocks = buffer.split('\n\n');
            buffer = blocks.pop() || '';
            for (const block of blocks) {
              const line = block.split('\n').find((l) => l.startsWith('data:'));
              if (!line) continue;
              const event = JSON.parse(line.slice(5).trim());
              if (event.type === 'semantic' && event.semantic_frame) {
                if (!streamMsg) {
                  streamMsg = {
                    role: 'assistant', text: '', sources: [], guardrail: '',
                    semanticFrame: event.semantic_frame, provenances: [], charts: [], reportMarkdown: null, meta: '',
                  };
                  session.messages.push(streamMsg);
                  streamMsg = session.messages[session.messages.length - 1];
                } else {
                  streamMsg.semanticFrame = event.semantic_frame;
                }
              } else if (event.type === 'tool_start' && event.step) {
                agentRun.value = [...agentRun.value, event.step];
              } else if (event.type === 'tool_done' && event.step) {
                const idx = agentRun.value.findIndex((s) => s.id === event.step.id);
                if (idx >= 0) {
                  agentRun.value.splice(idx, 1, event.step);
                } else {
                  agentRun.value = [...agentRun.value, event.step];
                }
              } else if (event.type === 'delta' && event.content) {
                if (!streamMsg) {
                  streamMsg = {
                    role: 'assistant', text: '', sources: [], guardrail: '',
                    semanticFrame: null, provenances: [], charts: [], reportMarkdown: null, meta: '',
                  };
                  session.messages.push(streamMsg);
                  streamMsg = session.messages[session.messages.length - 1];
                  agentStreaming.value = true;
                }
                if (!agentStreaming.value) agentStreaming.value = true;
                streamMsg.text += String(event.content);
                scrollAgent();
              } else if (event.type === 'done' && event.result) {
                doneReceived = true;
                applyFinalResult(event.result, streamMsg);
              } else if (event.type === 'error') {
                throw new Error(event.error || 'Agent 流式执行异常');
              }
            }
          }
          if (!doneReceived && streamMsg && !streamMsg.meta) {
            streamMsg.meta = '响应已完成';
          }
        }
      } catch (e) {
        agentRun.value = [{ id: 1, label: '能源 Agent', tool: '/api/agent', status: 'failed', evidence: {}, error: e.message }];
        session.plan = agentRun.value;
        const errPayload = { role: 'assistant', text: 'Agent 任务未完成，请确认后端已更新并重新启动。', meta: `error · ${e.message}` };
        if (streamMsg) Object.assign(streamMsg, errPayload);
        else session.messages.push(errPayload);
      }
      session.updatedAt = Date.now();
      agentBusy.value = false;
      agentStreaming.value = false;
      persistAgentSessions();
      scrollAgent();
    }

    // ---------- 切换与轮询 ----------
    async function switchTab(id) {
      tab.value = id;
      await nextTick();
      if (id === 'overview') drawArch();
      if (id === 'forecast') {
        if (fcData.value) drawForecast(fcData.value); else loadForecast();
      }
      if (id === 'dt') {
        if (dtData.value) { drawDt(dtData.value); drawDev(dtData.value, dtSelCohort.value); }
        else loadDt();
      }
      if (id === 'sim') {
        if (simData.value) { drawSim(simData.value); drawProf(simData.value); drawShare(simData.value); }
        else loadSim(parseFloat(simDelta.value), simWin.value);
      }
      if (id === 'replay') {
        if (replayData.value) { drawReplayMain(); drawReplaySub(); }
        else loadReplay();
      }
      if (id === 'chat') { scrollChat(); scrollAgent(); nextTick(() => renderAgentCharts()); }
    }
    async function pollQwen() {
      let shouldRetry = true;
      try {
        const h = await api('/api/health');
        healthOk.value = h.status === 'ok';
        qwenReady.value = !!h.qwen_ready;
        const webLabel = h.tavily_configured
          ? 'Tavily 全网检索'
          : (h.energy_web_enabled ? `受限联网 ${h.energy_web_domain_count || 0} 域` : '联网已关闭');
        const onlineLabel = h.deepseek_configured
          ? `${h.deepseek_model} · ${webLabel}`
          : '离线安全模式 · 待配置 API Key';
        agentOnlineStatus.value = onlineLabel;
        agentModelStatus.value = onlineLabel;
        chatStatus.value = qwenReady.value ? 'Qwen2.5-0.5B-Instruct · 在线' :
          (h.qwen_error ? '本地规则引擎 · 离线可用' : '模型加载中 · 规则引擎');
        shouldRetry = !qwenReady.value && !h.qwen_error;
      } catch (e) { healthOk.value = false; chatStatus.value = '后端未连接'; agentModelStatus.value = 'Agent 后端未连接'; }
      if (shouldRetry) setTimeout(pollQwen, 3000);
    }

    onMounted(async () => {
      window.addEventListener('resize', () => {
        Object.values(charts).forEach((c) => { if (!c.isDisposed()) c.resize(); });
        if (tab.value === 'overview') window.requestAnimationFrame(drawArch);
      });
      window.addEventListener('click', closeAgentSessionMenu);
      window.addEventListener('scroll', closeAgentSessionMenu, true);
      window.addEventListener('resize', closeAgentSessionMenu);
      window.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') {
          closeAgentSessionMenu();
          showScorecard.value = false;
        }
      });
      const updateClock = () => {
        systemClock.value = new Intl.DateTimeFormat('zh-CN', {
          hour12: false, month: '2-digit', day: '2-digit',
          hour: '2-digit', minute: '2-digit', second: '2-digit',
        }).format(new Date()).replace(/\//g, '.');
      };
      updateClock();
      window.setInterval(updateClock, 1000);
      await loadMetrics();
      await switchTab('overview');
      pollQwen();
      // 预取干预模拟（首次进页面即有数据）
      loadSim(parseFloat(simDelta.value), simWin.value);
    });

    return { tab, pages, currentPage, systemClock, metricList, deployedInfo, systemFacts, finalScorecard, finalScorecardSummary,
      qwenReady, healthOk, apiList, toast, switchTab,
      fcMode, fcDays, fcHours, fcShowRawQ, fcAutoScale, showScorecard, fcData, fcNote, fcLoading, fcError, loadForecast, toggleRawQuantiles, toggleYAxisScale, goDtFromForecast,
      dtMode, dtDate, dtQuickDates, dtData, dtSelCohort, dtMarkTime, dtLoading, dtCohortSummary, dtTopDevices, loadDt, selCohort,
      simWin, simDelta, simPresets, simData, simLoading, simPeakDesc, loadSim, onSimInput,
      replayView, replayPreset, replayDate, replayData, replayLoading, replayShowUpper, replayShowBand, replayShowRawQ90, replayKpis, replayReserveRows, loadReplay, switchReplayView, selectReplayDate, drawReplayMain,
      chatMsgs, chatInput, chatBusy, chatStatus, chatBody, suggestQ, ask, clearLocalChat,
      assistantMode, agentInput, agentBusy, agentStreaming, agentModelStatus, agentRun, expandedAgentStep, toggleAgentStep, agentCompletedCount, agentBody, agentSuggestQ, renderMarkdown,
      uploadedTable, tableFileInput, expandedSemanticMsgs, agentChartDomId, provenanceBadges, toggleSemanticDetail, formatSemanticParams, triggerTableUpload, onUploadTableFile, clearUploadedTable, exportAnalysisReport,
      agentSessions, activeAgentSessionId, activeAgentSession,
      agentSessionMenu, contextAgentSession,
      createAgentSession, selectAgentSession, openAgentSessionMenu, closeAgentSessionMenu,
      renameAgentSession, deleteAgentSession, sessionStamp, runAgent, scrollAgent };
  },
}).mount('#app');
