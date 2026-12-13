/* ==========================================================================
   Stolbov RAG System — frontend logic
   Загрузка вакансии → POST /api/analyze (локальная Ollama) → семь блоков.
   Пользовательский текст выводится только через textContent (без innerHTML).
   ========================================================================== */

'use strict';

const MAX_UPLOAD_SIZE = 10 * 1024 * 1024; // 10 МБ — синхронно с MAX_UPLOAD_SIZE
const MAX_TEXT_LENGTH = 50000;            // синхронно с MAX_TEXT_LENGTH
const ALLOWED_EXTENSIONS = ['pdf', 'docx', 'txt'];

const REQUIREMENT_LABELS = {
  required: 'обязательно',
  preferred: 'желательно',
  mentioned: 'упомянуто',
};

const KEYWORD_GROUPS = [
  ['technologies', 'Технологии'],
  ['professional_skills', 'Профессиональные навыки'],
  ['architecture', 'Архитектура'],
  ['tools_and_practices', 'Инструменты и практики'],
  ['domain_knowledge', 'Предметная область'],
];

const state = {
  mode: 'file',      // 'file' | 'text'
  file: null,
  analysis: null,
  processing: false,
};

const $ = (selector) => document.querySelector(selector);

const els = {
  tabs: document.querySelectorAll('.tab'),
  panelFile: $('#panel-file'),
  panelText: $('#panel-text'),
  tabFile: $('#tab-file'),
  tabText: $('#tab-text'),
  dropzone: $('#dropzone'),
  fileInput: $('#fileInput'),
  chooseFileBtn: $('#chooseFileBtn'),
  fileCard: $('#fileCard'),
  fileName: $('#fileName'),
  fileSize: $('#fileSize'),
  replaceFileBtn: $('#replaceFileBtn'),
  removeFileBtn: $('#removeFileBtn'),
  textarea: $('#vacancyText'),
  counter: $('#charCounter'),
  analyzeBtn: $('#analyzeBtn'),
  analyzeLabel: $('#analyzeLabel'),
  analyzeSpinner: $('#analyzeSpinner'),
  analyzeIcon: $('#analyzeIcon'),
  notice: $('#notice'),
  statusDot: $('#statusDot'),
  statusText: $('#statusText'),
  ollamaStatus: $('#ollamaStatus'),
  ragStatus: $('#ragStatus'),
  ragDot: $('#ragDot'),
  ragStatusText: $('#ragStatusText'),
  results: $('#results'),
  resultsGrid: $('#resultsGrid'),
  copyBtn: $('#copyBtn'),
  downloadBtn: $('#downloadBtn'),
  copyKeywordsBtn: $('#copyKeywordsBtn'),
};

/* --------------------------------------------------------------------------
   Вкладки «Загрузить файл» / «Вставить текст»
   -------------------------------------------------------------------------- */

function switchMode(mode) {
  state.mode = mode;
  const isFile = mode === 'file';

  els.tabFile.classList.toggle('is-active', isFile);
  els.tabText.classList.toggle('is-active', !isFile);
  els.tabFile.setAttribute('aria-selected', String(isFile));
  els.tabText.setAttribute('aria-selected', String(!isFile));
  els.tabFile.tabIndex = isFile ? 0 : -1;
  els.tabText.tabIndex = isFile ? -1 : 0;

  els.panelFile.hidden = !isFile;
  els.panelText.hidden = isFile;

  updateAnalyzeButton();
}

els.tabFile.addEventListener('click', () => switchMode('file'));
els.tabText.addEventListener('click', () => switchMode('text'));

// Стрелки влево/вправо переключают вкладки — базовая доступность tablist.
document.querySelector('.tabs').addEventListener('keydown', (event) => {
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  event.preventDefault();
  const nextMode = state.mode === 'file' ? 'text' : 'file';
  switchMode(nextMode);
  (nextMode === 'file' ? els.tabFile : els.tabText).focus();
});

/* --------------------------------------------------------------------------
   Файл: выбор, перетаскивание, валидация
   -------------------------------------------------------------------------- */

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}

function getExtension(name) {
  const index = name.lastIndexOf('.');
  return index === -1 ? '' : name.slice(index + 1).toLowerCase();
}

function validateFile(file) {
  const extension = getExtension(file.name);
  if (!ALLOWED_EXTENSIONS.includes(extension)) {
    return 'Неподдерживаемый формат. Допустимы PDF, DOCX и TXT.';
  }
  if (file.size === 0) {
    return 'Файл пустой. Выберите другой файл.';
  }
  if (file.size > MAX_UPLOAD_SIZE) {
    return `Файл слишком большой: ${formatBytes(file.size)}. Максимум — 10 МБ.`;
  }
  return null;
}

function selectFile(file) {
  const error = validateFile(file);
  if (error) {
    showNotice(error, 'error');
    return;
  }

  state.file = file;
  els.fileName.textContent = file.name;
  els.fileSize.textContent = `${formatBytes(file.size)} · ${getExtension(file.name).toUpperCase()}`;
  els.dropzone.hidden = true;
  els.fileCard.hidden = false;
  hideNotice();
  resetAnalysis();
  updateAnalyzeButton();
}

function clearFile() {
  state.file = null;
  els.fileInput.value = '';
  els.fileCard.hidden = true;
  els.dropzone.hidden = false;
  resetAnalysis();
  updateAnalyzeButton();
}

function openFilePicker() {
  els.fileInput.click();
}

els.chooseFileBtn.addEventListener('click', (event) => {
  event.stopPropagation();
  openFilePicker();
});

els.dropzone.addEventListener('click', openFilePicker);

els.replaceFileBtn.addEventListener('click', openFilePicker);
els.removeFileBtn.addEventListener('click', () => {
  clearFile();
  hideNotice();
});

els.fileInput.addEventListener('change', () => {
  const [file] = els.fileInput.files;
  if (file) selectFile(file);
});

['dragenter', 'dragover'].forEach((type) => {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.classList.add('is-dragover');
  });
});

['dragleave', 'dragend'].forEach((type) => {
  els.dropzone.addEventListener(type, () => {
    els.dropzone.classList.remove('is-dragover');
  });
});

els.dropzone.addEventListener('drop', (event) => {
  event.preventDefault();
  els.dropzone.classList.remove('is-dragover');
  const [file] = event.dataTransfer.files;
  if (file) selectFile(file);
});

// Не даём браузеру открыть файл, брошенный мимо зоны загрузки.
window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());

/* --------------------------------------------------------------------------
   Текст вакансии
   -------------------------------------------------------------------------- */

function updateCounter() {
  const length = els.textarea.value.length;
  els.counter.textContent = `${length.toLocaleString('ru-RU')} / ${MAX_TEXT_LENGTH.toLocaleString('ru-RU')}`;
  els.counter.parentElement.classList.toggle('is-limit', length >= MAX_TEXT_LENGTH);
}

els.textarea.addEventListener('input', () => {
  resetAnalysis();
  updateCounter();
  updateAnalyzeButton();
});

/* --------------------------------------------------------------------------
   Общее состояние кнопки анализа и сообщения
   -------------------------------------------------------------------------- */

function hasInput() {
  if (state.mode === 'file') return Boolean(state.file);
  return els.textarea.value.trim().length > 0;
}

function updateAnalyzeButton() {
  els.analyzeBtn.disabled = state.processing || !hasInput();
}

function showNotice(message, kind = 'info') {
  els.notice.textContent = message;
  els.notice.dataset.state = kind;
  els.notice.hidden = false;
}

function hideNotice() {
  els.notice.hidden = true;
  els.notice.textContent = '';
  delete els.notice.dataset.state;
}

function setProcessing(isProcessing) {
  state.processing = isProcessing;
  els.analyzeBtn.setAttribute('aria-busy', String(isProcessing));
  els.analyzeLabel.textContent = isProcessing
    ? 'Нейросеть анализирует вакансию…'
    : 'Анализировать вакансию';
  els.analyzeSpinner.hidden = !isProcessing;
  els.analyzeIcon.hidden = isProcessing;
  updateAnalyzeButton();
}

function resetAnalysis() {
  state.analysis = null;
  els.results.hidden = true;
  els.copyBtn.disabled = true;
  els.downloadBtn.disabled = true;
  els.copyKeywordsBtn.disabled = true;
}

async function readErrorMessage(response) {
  try {
    const data = await response.json();
    if (data && typeof data.detail === 'string') return data.detail;
  } catch {
    // тело может быть не JSON
  }
  return `Ошибка сервера (HTTP ${response.status}).`;
}

async function analyzeJob() {
  if (state.processing) {
    showNotice('Анализ уже выполняется. Дождитесь завершения текущего запроса.', 'info');
    return;
  }
  hideNotice();

  const text = els.textarea.value.trim();
  let formData;

  if (state.mode === 'file') {
    if (!state.file) {
      showNotice('Добавьте файл вакансии или вставьте её текст.', 'error');
      return;
    }

    const error = validateFile(state.file);
    if (error) {
      showNotice(error, 'error');
      return;
    }

    formData = new FormData();
    formData.append('file', state.file, state.file.name);
  } else {
    if (!text) {
      showNotice('Вставьте текст вакансии.', 'error');
      return;
    }

    formData = new FormData();
    formData.append('text', text);
  }

  resetAnalysis();
  setProcessing(true);
  showNotice(
    'Нейросеть анализирует вакансию. Это может занять от нескольких секунд до пары минут — не закрывайте страницу.',
    'info',
  );

  try {
    const response = await fetch('/api/analyze', {
      method: 'POST',
      body: formData,
      headers: { Accept: 'application/json' },
    });

    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }

    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error('Сервер вернул некорректный ответ.');
    }

    if (!data || typeof data !== 'object' || !data.general_info) {
      throw new Error('Сервер вернул ответ неожиданной структуры.');
    }

    const stats = renderAnalysis(data);

    if (stats.guideCount === 0) {
      showNotice('Анализ готов: сформированы все семь блоков.', 'success');
    } else if (stats.totalSources === 0) {
      showNotice(
        'Анализ готов: справочник сформирован без материалов локальной базы знаний.',
        'info',
      );
    } else if (stats.withSources < stats.guideCount) {
      showNotice(
        'Анализ готов: справочник сформирован частично — материалы найдены не для всех технологий.',
        'info',
      );
    } else {
      showNotice(
        'Анализ готов: справочник дополнен материалами локальной базы знаний.',
        'success',
      );
    }
  } catch (error) {
    const message = error instanceof TypeError
      ? 'Сервер недоступен. Проверьте, что приложение запущено.'
      : error.message;
    showNotice(message || 'Не удалось выполнить анализ. Попробуйте ещё раз.', 'error');
  } finally {
    setProcessing(false);
  }
}

els.analyzeBtn.addEventListener('click', analyzeJob);

/* --------------------------------------------------------------------------
   Безопасный рендеринг результата
   -------------------------------------------------------------------------- */

function makeElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function displayValue(value) {
  if (value === null || value === undefined || value === '') return 'Не указано';
  return String(value);
}

const numberFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 0 });

function formatSalary(info) {
  const min = info.salary_min;
  const max = info.salary_max;

  if (min === null || min === undefined) {
    if (max === null || max === undefined) return 'Не указана';
  }

  let range;
  if (min !== null && min !== undefined && max !== null && max !== undefined) {
    range = `${numberFormat.format(min)} — ${numberFormat.format(max)}`;
  } else if (min !== null && min !== undefined) {
    range = `от ${numberFormat.format(min)}`;
  } else {
    range = `до ${numberFormat.format(max)}`;
  }

  if (info.salary_currency) range += ` ${info.salary_currency}`;
  if (info.salary_period) range += ` ${info.salary_period}`;
  return range;
}

function appendList(container, items, className) {
  const list = makeElement('ul', className);
  items.forEach((item) => list.append(makeElement('li', null, item)));
  container.append(list);
}

function renderGeneralInfo(info, body) {
  const grid = makeElement('dl', 'info-grid');
  const rows = [
    ['Должность', info.position],
    ['Зарплата', formatSalary(info)],
    ['Опыт', info.experience],
    ['Тип занятости', info.employment_type],
    ['Оформление', info.contract_type],
    ['График', info.schedule],
    ['Рабочие часы', info.working_hours],
    ['Формат работы', info.work_format],
    ['Уровень', info.seniority],
  ];

  rows.forEach(([label, value]) => {
    grid.append(
      makeElement('dt', null, label),
      makeElement('dd', null, displayValue(value)),
    );
  });

  body.append(grid);

  if (info.summary) {
    body.append(makeElement('p', 'info-summary', info.summary));
  }
}

function renderResponsibilities(items, body) {
  if (!items.length) {
    body.append(makeElement('p', 'empty-note', 'Не указано'));
    return;
  }

  const list = makeElement('div', 'resp-list');
  items.forEach((item) => {
    const card = makeElement('div', 'resp-item');
    card.append(
      makeElement('h4', null, item.title),
      makeElement('p', null, item.description),
    );
    list.append(card);
  });
  body.append(list);
}

function renderStringList(items, body) {
  if (!items.length) {
    body.append(makeElement('p', 'empty-note', 'Не указано'));
    return;
  }
  appendList(body, items, 'requirement-list');
}

function renderStack(items, body) {
  if (!items.length) {
    body.append(makeElement('p', 'empty-note', 'Не указано'));
    return;
  }

  const list = makeElement('div', 'stack-list');
  items.forEach((tech) => {
    const item = makeElement('div', 'stack-item');
    const head = makeElement('div', 'stack-head');

    head.append(makeElement('strong', 'stack-name', tech.name));
    head.append(makeElement('span', 'badge badge-category', tech.category));

    const typeLabel = REQUIREMENT_LABELS[tech.requirement_type] || tech.requirement_type;
    head.append(makeElement('span', `badge badge-${tech.requirement_type}`, typeLabel));

    item.append(head);
    if (tech.description) {
      item.append(makeElement('p', 'stack-desc', tech.description));
    }
    list.append(item);
  });

  body.append(list);
}

function renderKeywords(keywords, body) {
  const groups = makeElement('div', 'keyword-groups');
  let hasKeywords = false;

  KEYWORD_GROUPS.forEach(([key, title]) => {
    const items = Array.isArray(keywords[key]) ? keywords[key] : [];
    const group = makeElement('div', 'keyword-group');
    const chips = makeElement('div', 'keyword-chips');

    group.append(makeElement('h4', 'keyword-group-title', title));

    if (!items.length) {
      chips.append(makeElement('span', 'empty-note', 'Не указано'));
    } else {
      hasKeywords = true;
      items.forEach((item) => {
        const chip = makeElement(
          'span',
          `keyword-chip keyword-${item.requirement_type}`,
          item.keyword,
        );
        chip.title = REQUIREMENT_LABELS[item.requirement_type] || '';
        chips.append(chip);
      });
    }

    group.append(chips);
    groups.append(group);
  });

  body.append(groups);
  els.copyKeywordsBtn.disabled = !hasKeywords;
}

function isSafeHttpUrl(value) {
  if (typeof value !== 'string') return false;
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:';
  } catch {
    return false;
  }
}

function renderGuide(items, body) {
  if (!items.length) {
    body.append(makeElement('p', 'empty-note', 'Не указано'));
    return;
  }

  const list = makeElement('div', 'guide-list');
  items.forEach((item) => {
    const card = makeElement('div', 'guide-item');
    const head = makeElement('div', 'guide-head');
    head.append(makeElement('h4', 'guide-name', item.name));

    if (item.requirement_type) {
      const requirement = REQUIREMENT_LABELS[item.requirement_type] || item.requirement_type;
      head.append(makeElement(
        'span',
        `badge badge-${item.requirement_type}`,
        requirement,
      ));
    }
    card.append(head);

    if (item.short_definition) {
      card.append(makeElement('p', 'guide-definition', item.short_definition));
    }

    if (Array.isArray(item.what_to_learn) && item.what_to_learn.length) {
      card.append(makeElement('h5', 'guide-subtitle', 'Что изучить'));
      appendList(card, item.what_to_learn, 'guide-topics');
    }

    if (Array.isArray(item.interview_topics) && item.interview_topics.length) {
      card.append(makeElement('h5', 'guide-subtitle', 'Темы для собеседования'));
      appendList(card, item.interview_topics, 'guide-topics');
    }

    if (isSafeHttpUrl(item.documentation_url)) {
      const link = makeElement('a', 'doc-link', 'Официальная документация');
      link.href = item.documentation_url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      card.append(link);
    }

    const sources = Array.isArray(item.sources) ? item.sources : [];
    if (sources.length) {
      card.append(makeElement('h5', 'guide-subtitle', 'Источники из локальной базы знаний'));
      const sourceList = makeElement('ul', 'guide-sources');
      sources.forEach((source) => {
        const score = typeof source.similarity_score === 'number'
          ? source.similarity_score.toFixed(4)
          : '';
        const text = score
          ? `${source.document_title} — ${source.section} (${score})`
          : `${source.document_title} — ${source.section}`;
        sourceList.append(makeElement('li', null, text));
      });
      card.append(sourceList);
      card.append(makeElement(
        'p',
        'guide-caption',
        'Материалы найдены в локальной базе знаний.',
      ));
    } else {
      card.append(makeElement(
        'p',
        'guide-caption guide-caption-empty',
        'В локальной базе знаний пока нет подходящих материалов.',
      ));
    }

    list.append(card);
  });

  body.append(list);
}

function renderAnalysis(analysis) {
  state.analysis = analysis;

  const bodies = {};
  els.resultsGrid.querySelectorAll('.result-card').forEach((card) => {
    bodies[card.dataset.section] = card.querySelector('.result-body');
  });

  Object.values(bodies).forEach((body) => body.replaceChildren());

  renderGeneralInfo(analysis.general_info || {}, bodies.summary);
  renderResponsibilities(analysis.responsibilities || [], bodies.responsibilities);
  renderStringList(analysis.required_requirements || [], bodies.required);
  renderStringList(analysis.preferred_requirements || [], bodies.preferred);
  renderStack(analysis.technology_stack || [], bodies.stack);
  renderKeywords(analysis.resume_keywords || {}, bodies.keywords);

  const guide = Array.isArray(analysis.technology_guide) ? analysis.technology_guide : [];
  renderGuide(guide, bodies.technologies);

  els.results.hidden = false;
  els.copyBtn.disabled = false;
  els.downloadBtn.disabled = false;
  els.results.scrollIntoView({ behavior: 'smooth', block: 'start' });

  const totalSources = guide.reduce((sum, item) => (
    sum + (Array.isArray(item.sources) ? item.sources.length : 0)
  ), 0);
  const withSources = guide.filter((item) => (
    Array.isArray(item.sources) && item.sources.length > 0
  )).length;

  return { guideCount: guide.length, totalSources, withSources };
}

/* --------------------------------------------------------------------------
   Ключевые слова, копирование и экспорт Markdown
   -------------------------------------------------------------------------- */

function buildKeywordsText(analysis) {
  if (!analysis?.resume_keywords) return '';

  return KEYWORD_GROUPS
    .map(([key, title]) => {
      const items = Array.isArray(analysis.resume_keywords[key])
        ? analysis.resume_keywords[key]
        : [];
      if (!items.length) return '';
      return `${title}:\n${items.map((item) => item.keyword).join('\n')}`;
    })
    .filter(Boolean)
    .join('\n\n');
}

async function copyText(text, successMessage) {
  try {
    await navigator.clipboard.writeText(text);
    showNotice(successMessage, 'success');
  } catch {
    showNotice(
      'Не удалось скопировать. Проверьте разрешение браузера на доступ к буферу обмена.',
      'error',
    );
  }
}

els.copyKeywordsBtn.addEventListener('click', () => {
  if (!state.analysis) return;
  const text = buildKeywordsText(state.analysis);
  if (!text) {
    showNotice('В анализе нет ключевых слов для копирования.', 'error');
    return;
  }
  copyText(text, 'Ключевые слова скопированы в буфер обмена.');
});

async function requestMarkdown() {
  const response = await fetch('/api/export/markdown', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(state.analysis),
  });

  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }

  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('Сервер вернул некорректный Markdown-ответ.');
  }

  if (!data || typeof data.markdown !== 'string') {
    throw new Error('Сервер не вернул Markdown.');
  }

  return data;
}

function exportErrorMessage(error, fallback) {
  if (error instanceof TypeError) {
    return 'Сервер недоступен. Проверьте, что приложение запущено.';
  }
  return error.message || fallback;
}

els.copyBtn.addEventListener('click', async () => {
  if (!state.analysis || els.copyBtn.disabled) return;

  els.copyBtn.disabled = true;
  try {
    const { markdown } = await requestMarkdown();
    await copyText(markdown, 'Анализ скопирован в буфер обмена.');
  } catch (error) {
    showNotice(exportErrorMessage(error, 'Не удалось скопировать анализ.'), 'error');
  } finally {
    els.copyBtn.disabled = false;
  }
});

els.downloadBtn.addEventListener('click', async () => {
  if (!state.analysis || els.downloadBtn.disabled) return;

  els.downloadBtn.disabled = true;
  try {
    const { markdown, filename } = await requestMarkdown();
    const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);

    try {
      const link = document.createElement('a');
      link.href = url;
      link.download = filename || 'vacancy-analysis.md';
      document.body.append(link);
      link.click();
      link.remove();
    } finally {
      URL.revokeObjectURL(url);
    }

    showNotice('Markdown-файл сформирован и скачивается.', 'success');
  } catch (error) {
    // Технические детали (например, сбой Blob API) пользователю не показываем.
    showNotice('Не удалось скачать результат. Попробуйте ещё раз.', 'error');
  } finally {
    els.downloadBtn.disabled = false;
  }
});

/* --------------------------------------------------------------------------
   Состояние Ollama
   -------------------------------------------------------------------------- */

const OLLAMA_LABELS = {
  online: 'Ollama подключена',
  offline: 'Ollama недоступна',
  model_missing: 'Модель не установлена',
  unknown: 'Ollama: не проверено',
};

const RAG_LABELS = {
  ready: 'RAG готов',
  index_missing: 'Индекс отсутствует',
  index_incompatible: 'Требуется переиндексация',
  embedding_model_missing: 'Embedding-модель недоступна',
  unknown: 'RAG: не проверено',
};

function setOllamaState(stateName, label, tooltip) {
  els.statusDot.dataset.state = stateName;
  els.statusText.textContent = label;
  if (tooltip) els.ollamaStatus.title = tooltip;
}

function setRagState(stateName, label, tooltip) {
  els.ragDot.dataset.state = stateName;
  els.ragStatusText.textContent = label;
  if (tooltip) els.ragStatus.title = tooltip;
}

async function checkHealth() {
  setOllamaState('checking', 'Проверка подключения…');
  setRagState('checking', 'RAG: проверка…');

  try {
    const response = await fetch('/api/health', {
      headers: { Accept: 'application/json' },
      cache: 'no-store',
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    const ollama = data.ollama ?? {};
    const statusName = ollama.status in OLLAMA_LABELS ? ollama.status : 'unknown';
    const label = OLLAMA_LABELS[statusName];
    const tooltip = ollama.message
      || (ollama.model ? `Модель: ${ollama.model} · ${ollama.base_url ?? ''}` : 'Состояние подключения к Ollama');

    const dotState = statusName === 'online'
      ? 'ok'
      : statusName === 'offline'
        ? 'error'
        : statusName === 'model_missing'
          ? 'warning'
          : 'unknown';

    setOllamaState(dotState, label, tooltip);

    const rag = data.rag ?? {};
    const ragStatus = rag.status in RAG_LABELS ? rag.status : 'unknown';
    const ragLabel = RAG_LABELS[ragStatus];
    const ragTooltip = rag.message
      || (rag.embedding_model
        ? `Модель: ${rag.embedding_model} · документов: ${rag.document_count ?? '—'} `
          + `· чанков: ${rag.chunk_count ?? '—'}`
        : 'Состояние локальной базы знаний');

    const ragDotState = ragStatus === 'ready'
      ? 'ok'
      : ragStatus === 'index_missing' || ragStatus === 'index_incompatible'
        ? 'warning'
        : ragStatus === 'embedding_model_missing'
          ? 'error'
          : 'unknown';

    setRagState(ragDotState, ragLabel, ragTooltip);

    if ((statusName === 'offline' || statusName === 'model_missing') && ollama.message) {
      showNotice(ollama.message, 'error');
    }

    if (ragStatus !== 'ready' && rag.message && els.notice.hidden) {
      showNotice(`RAG: ${rag.message}`, 'info');
    }
  } catch {
    setOllamaState('error', 'Ollama недоступна', 'FastAPI не отвечает на /api/health');
    setRagState('unknown', 'RAG: не проверено', 'FastAPI не отвечает на /api/health');
  }
}

/* --------------------------------------------------------------------------
   Инициализация
   -------------------------------------------------------------------------- */

updateCounter();
updateAnalyzeButton();
resetAnalysis();
checkHealth();
