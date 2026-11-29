// Two languages, chosen by the browser on first visit.
// Static page, no build step: every string lives here, the DOM carries keys.

const DICT = {
  ru: {
    'doc.title': 'NumFast · GPU без CUDA — демо в браузере',
    'howto.title': 'Что вы видите',
    'howto.s1': 'Возьмите ряд — свой файл или пример. Ряд режется на перекрывающиеся куски длиной m.',
    'howto.s2': 'Первый кусок считается образцом. Алгоритм ищет, где ещё в этом ряду встречается такая же форма, и считает расстояние до каждой позиции.',
    'howto.s3': 'На графике: зелёная полоса — образец, синие — найденные повторы, оранжевая — место, не похожее ни на что.',
    'howto.note': 'Это профиль расстояний — одна строка той таблицы, из которой строится матричный профиль stumpy. Всё считается на вашем GPU.',

    'res.title': 'Результат',
    'res.template': 'Образец: позиции {a}–{b} ({m} точек)',
    'res.repeats': 'Найдено повторов: {n}',
    'res.th.pos': 'Позиция',
    'res.th.dist': 'Расстояние',
    'res.th.neighbor': 'Сосед',
    'res.anomaly': 'Самое непохожее место: позиция {pos}, расстояние {dist}',
    'res.share': 'Доля позиций, похожих на образец (d ≤ {t}): {pct}',
    'res.none': 'Повторов не найдено — форма уникальна для этого ряда.',
    'res.head.mass': 'Где ещё встречается образец',
    'res.head.dot': 'Скалярное произведение: максимум на позиции {pos}',
    'res.head.stats': 'Скользящее среднее: минимум {min} на позиции {pmin}, максимум {max} на позиции {pmax}',
    'res.head.nn': 'Ближайший сосед образца',
    'res.head.matrix': 'Профиль по всему ряду',
    'res.motif': 'Самый повторяемый паттерн: позиция {pos}, ближайший сосед {neighbor}, расстояние {dist}',
    'res.unique': 'Самое уникальное место: позиция {pos}, расстояние {dist}',
    'res.motifs': 'Топ повторяемых паттернов',
    'res.batch.title': 'Что нашлось в батче',
    'res.batch.empty': 'Повторов не найдено ни в одном ряду.',
    'res.batch.found': 'Рядов с найденным повтором: {n} из {total}. Лучший — {name}: позиция {pos}, расстояние {dist}.',
    'res.batch.th.series': 'Ряд',
    'res.batch.th.pos': 'Позиция повтора',
    'res.batch.th.dist': 'Расстояние',
    'hero.h1': 'GPU-вычисления там, где нет CUDA',
    'hero.lead': 'Одно и то же ядро на WGSL считается на любой видеокарте: NVIDIA, AMD, Intel, Apple. Через Vulkan, DX12, Metal или прямо в браузере через WebGPU. Без драйверов CUDA, без установки, без прав администратора.',
    'hero.note': 'Этот сайт ничего не отправляет на сервер: данные и вычисления остаются в вашем устройстве.',

    'device.title': 'Ваше устройство',
    'device.adapter': 'Адаптер',
    'device.browser': 'Браузер / ОС',
    'device.cores': 'Ядер CPU',
    'device.maxBuffer': 'Буфер (факт)',
    'device.maxBinding': 'Привязка (факт)',
    'device.adapterBuffer': 'Буфер (предел браузера)',
    'device.adapterBinding': 'Привязка (предел браузера)',
    'device.shared': 'Общая память workgroup',
    'device.platform': 'Платформа',
    'device.cpu': 'Процессор',
    'device.threads': 'потоков',
    'device.ram': 'Память',
    'device.wasm': 'WASM',
    'device.warming': 'прогрев',
    'device.compiling': 'компилируем ядра…',
    'device.note': 'Данные не покидают устройство: буферы создаются в вашем GPU, сервера нет.',
    'device.unsupported': 'WebGPU недоступен',

    'data.title': '1. Данные',
    'data.genEcg': 'ЭКГ-подобный ряд · 262 144',
    'data.genWalk': 'Случайное блуждание · 1 048 576',
    'data.genBatch': '50 датчиков × 20 000',
    'data.upload': '+ Загрузить свои файлы (CSV, TSV, .npy, .json)',
    'data.hint': 'Нажмите кнопку с примером или загрузите файлы. Всё считается локально.',
    'data.loaded': 'Загружено рядов: {n}. Первый можно считать по кнопкам ниже.',
    'data.duplicate': 'Уже загружено, пропущено: {name}',
    'data.cleared': 'Данные очищены.',

    'single.title': '2. Одна функция',
    'single.series': 'Ряд',
    'single.window': 'Окно m',
    'single.dot': 'Скользящее произведение',
    'single.mass': 'Профиль расстояний',
    'single.stats': 'Скользящая статистика',
    'single.nn': 'Ближайший сосед',
    'single.stump': 'Матричный профиль',
    'single.gpu': 'GPU, мс',
    'single.cpu': 'CPU (JS), мс',
    'single.speed': 'Ускорение на выход',
    'single.err': 'Ошибка к эталону',
    'single.needData': 'Сначала добавьте ряд.',
    'single.windowTooBig': 'Окно должно быть меньше ряда.',
    'single.computing': 'считаем…',
    'single.truncated': 'взяты первые {n} точек: матричный профиль квадратичный',
    'single.stages': 'стадии: загрузка {up} мс · счёт {disp} мс · вычитка {rb} мс',
    'single.refCapped': 'эталон на первых {n} выходах из {total}',
    'single.chunks': 'чанков: {n} (ряд больше лимита буфера)',
    'single.shareDone': 'результат скопирован — можно вставить в чат',
    'chart.hint': 'колесо = зум · перетаскивание = сдвиг · двойной клик = сброс · полоса = перемотка · цветные метки = переход',
    'chart.empty': 'запустите функцию — здесь появится график результата',
    'single.error': 'ошибка: {msg}',
    'single.noGpu': 'WebGPU недоступен: {msg}',

    'task.dot': 'скользящее произведение',
    'task.mass': 'профиль расстояний',
    'task.stats': 'скользящее среднее',
    'task.nn': 'ближайший сосед',
    'task.stump': 'матричный профиль',
    'task.nnDetail': 'ближайший сосед · индекс {idx} · расстояние {dist}',

    'batch.title': '3. Батч: много рядов × много окон',
    'batch.lead': 'Главное свойство библиотеки: считать пачку задач за один проход, держа данные на устройстве, вместо «загрузил-посчитал-забрал» на каждый вызов.',
    'batch.count': 'Рядов',
    'batch.len': 'Длина',
    'batch.windows': 'Окна',
    'batch.run': 'Посчитать батч',
    'batch.runOne': 'То же по одному (для сравнения)',
    'batch.tasks': 'Задач',
    'batch.batchMs': 'Батч, мс',
    'batch.oneMs': 'По одному, мс',
    'batch.gain': 'Выигрыш батча',
    'batch.computing': 'считаем {tasks} задач…',
    'batch.oneComputing': 'считаем по одному: {tasks} вызовов…',
    'batch.detail': 'батч по стадиям: загрузка {up} мс · счёт {disp} мс · вычитка {rb} мс · {rate} задач/с',
    'batch.needBatch': 'Теперь запустите батч, чтобы сравнить.',
    'batch.explain': 'Батч держит данные на устройстве: одна загрузка и одна вычитка на всю пачку.',
    'batch.badWindows': 'укажите хотя бы одно окно',
    'batch.noGpu': 'WebGPU недоступен',

    'checks.title': 'Проверки на этом устройстве',
    'checks.lead': 'Те же проверки, что проходит ядро: сверка с эталоном float64, константные участки, матричный профиль с индексами, double-float. Нажмите — и увидите, что ваш GPU считает правильно.',
    'checks.run': 'Прогнать проверки',
    'checks.running': 'считаем на этом устройстве…',
    'checks.passed': 'Проверки: {n} из {total} · {ms} мс',
    'checks.failed': 'Проверки: провалено {n} из {total}',
    'checks.name': 'Проверка',
    'checks.detail': 'Результат',
    'checks.gpu': 'GPU f32, мс',
    'checks.cpu': 'CPU (JS), мс',
    'checks.time': 'Время',
    'checks.note': 'CPU-колонка — не STUMPY: сама библиотека это Python плюс numba, в браузере она не запускается. Это эквивалентная реализация на том же устройстве, чтобы видеть порядок величин. Настоящие числа STUMPY на этом железе — в таблице «Замерено» ниже. Строка WASM — переносимый CPU-тир: на этой операции он не быстрее JS, и это ожидаемо.',
    'checks.precision': 'Точность: float32 против double-float',
    'checks.precisionLead': 'Это ровно тот случай, на котором падают шесть тестов STUMPY: значения около 10⁵, допуск 1.5e-07. float32 его не выполняет по определению — один ulp на 10⁵ равен 0.0078.',

    'gallery.title': '4. Результаты по устройствам',
    'gallery.lead': 'Замеры хранятся только у вас в браузере. Можно скопировать строку результата и поделиться ею — или выгрузить всю галерею файлом.',
    'gallery.copy': 'Скопировать последний результат',
    'gallery.export': 'Выгрузить галерею',
    'gallery.import': 'Загрузить галерею',
    'gallery.clear': 'Очистить',
    'gallery.empty': 'Пока пусто: посчитайте что-нибудь — строки появятся здесь.',
    'gallery.when': 'Когда',
    'gallery.device': 'Устройство',
    'gallery.env': 'Среда',
    'gallery.task': 'Задача',
    'gallery.gpu': 'GPU, мс',
    'gallery.cpu': 'CPU, мс',
    'gallery.speed': '×',
    'gallery.err': 'Ошибка',
    'gallery.needRun': 'сначала посчитайте что-нибудь',
    'gallery.importFail': 'импорт не удался: {msg}',

    'about.title': 'Что это за библиотека',
    'about.p1': 'NumFast — вычислительное ядро, которое собирается как конструктор. Каждая возможность это расширение: манифест, точка входа с <code>setup(kernel)</code> и реализация в <code>_lib/</code>. Подключил папку — в ядре появились новые функции, без пересборки и без перезапуска.',
    'about.p2': 'Один и тот же WGSL-код исполняется в Python (wgpu-py → Vulkan/DX12/Metal), в Node и в браузере (WebGPU), и в WASM-сборке для окружений без GPU. Стек, устройство и операционная система выбираются на месте, математика остаётся той же.',
    'about.why': 'Почему это быстро',
    'about.p3': 'На не-CUDA бэкендах узкое место — не качество ядра, а число запусков: накладные расходы на диспатч там в 3-5 раз выше, чем в CUDA. Поэтому выигрывает тот, кто сливает проходы и держит данные на устройстве. Здесь скользящее произведение считается тайловым ядром: рабочая группа из 256 потоков даёт 256 выходов, а кусок ряда загружается в общую память один раз и переиспользуется всеми потоками.',
    'about.measured': 'Замерено, а не обещано',
    'about.th1': 'Задача',
    'about.th2': 'NumFast (RTX 2060, Vulkan)',
    'about.th3': 'stumpy.mass, CPU',
    'about.th4': 'Ускорение',
    'about.accuracy': 'Точность: 1e-6 относительно float64-эталона на непрерывных данных, до 5e-4 на почти константных участках. Считаем в float32; для профиля расстояний этого достаточно, для бит-в-бит совпадения с float64 — нет.',
    'about.limits': 'Границы, о которых честно',
    'about.l1': 'Арифметика O(n·m): при m около 20 000 FFT-путь выигрывает примерно вдвое.',
    'about.l2': 'Передача данных туда-обратно (~4 мс на 4 МБ) съедает выигрыш на коротких задачах.',
    'about.l3': 'Браузер ограничивает размер одного буфера (обычно 128-256 МБ); длинные ряды считаются чанками с перекрытием на окно.',
    'about.l4': 'Профиль расстояний — не весь матричный профиль: квадратичный поиск соседей это следующий шаг.',
    'about.memory': 'Про память', 
    'about.p4': 'Лимит на буфер — это не «сколько есть памяти», а правило браузера на одно выделение. NumFast выделяет память небольшими блоками и считает длинные ряды чанками, поэтому ряд любого размера обрабатывается целиком: ограничение превращается в число проходов, а не в отказ.',

    'footer.left': 'NumFast · AGPL-3.0 · ядро и расширения',
    'footer.right': 'WebGPU',

    'err.read': 'не удалось прочитать {name}: {msg}',
  },

  en: {
    'doc.title': 'NumFast · GPU without CUDA — browser demo',
    'howto.title': 'What you are looking at',
    'howto.s1': 'Pick a series — your own file or a sample. The series is cut into overlapping windows of length m.',
    'howto.s2': 'The first window becomes the template. The algorithm finds where the same shape occurs elsewhere in the series and measures the distance to every position.',
    'howto.s3': 'On the chart: green band = template, blue = found repeats, orange = the place that looks like nothing else.',
    'howto.note': 'This is the distance profile — one row of the table the stumpy matrix profile is built from. Everything runs on your GPU.',

    'res.title': 'Result',
    'res.template': 'Template: positions {a}–{b} ({m} points)',
    'res.repeats': 'Repeats found: {n}',
    'res.th.pos': 'Position',
    'res.th.dist': 'Distance',
    'res.th.neighbor': 'Neighbour',
    'res.anomaly': 'Least similar place: position {pos}, distance {dist}',
    'res.share': 'Share of positions similar to the template (d ≤ {t}): {pct}',
    'res.none': 'No repeats found — this shape is unique in the series.',
    'res.head.mass': 'Where the template repeats',
    'res.head.dot': 'Dot product: maximum at position {pos}',
    'res.head.stats': 'Rolling mean: minimum {min} at {pmin}, maximum {max} at {pmax}',
    'res.head.nn': 'Nearest neighbour of the template',
    'res.head.matrix': 'Profile over the whole series',
    'res.motif': 'Most repeated pattern: position {pos}, nearest neighbour {neighbor}, distance {dist}',
    'res.unique': 'Most unique place: position {pos}, distance {dist}',
    'res.motifs': 'Top repeated patterns',
    'res.batch.title': 'What the batch found',
    'res.batch.empty': 'No repeats found in any series.',
    'res.batch.found': 'Series with a found repeat: {n} of {total}. Best — {name}: position {pos}, distance {dist}.',
    'res.batch.th.series': 'Series',
    'res.batch.th.pos': 'Repeat position',
    'res.batch.th.dist': 'Distance',
    'hero.h1': 'GPU compute where there is no CUDA',
    'hero.lead': 'The same WGSL kernel runs on any GPU: NVIDIA, AMD, Intel, Apple. Through Vulkan, DX12, Metal or directly in the browser via WebGPU. No CUDA drivers, no install, no admin rights.',
    'hero.note': 'This site sends nothing to a server: your data and the computation stay on your device.',

    'device.title': 'Your device',
    'device.adapter': 'Adapter',
    'device.browser': 'Browser / OS',
    'device.cores': 'CPU cores',
    'device.maxBuffer': 'Buffer (actual)',
    'device.maxBinding': 'Binding (actual)',
    'device.adapterBuffer': 'Buffer (browser cap)',
    'device.adapterBinding': 'Binding (browser cap)',
    'device.shared': 'Workgroup memory',
    'device.platform': 'Platform',
    'device.cpu': 'Processor',
    'device.threads': 'threads',
    'device.ram': 'Memory',
    'device.wasm': 'WASM',
    'device.warming': 'warm-up',
    'device.compiling': 'compiling kernels…',
    'device.note': 'Data never leaves the device: buffers live in your GPU, there is no server.',
    'device.unsupported': 'WebGPU unavailable',

    'data.title': '1. Data',
    'data.genEcg': 'ECG-like signal · 262,144',
    'data.genWalk': 'Random walk · 1,048,576',
    'data.genBatch': '50 sensors × 20,000',
    'data.upload': '+ Upload your files (CSV, TSV, .npy, .json)',
    'data.hint': 'Press a sample button or upload files. Everything runs locally.',
    'data.loaded': 'Series loaded: {n}. The first one can be computed below.',
    'data.duplicate': 'Already loaded, skipped: {name}',
    'data.cleared': 'Data cleared.',

    'single.title': '2. One function',
    'single.series': 'Series',
    'single.window': 'Window m',
    'single.dot': 'Sliding dot product',
    'single.mass': 'Distance profile',
    'single.stats': 'Rolling statistics',
    'single.nn': 'Nearest neighbour',
    'single.stump': 'Matrix profile',
    'single.gpu': 'GPU, ms',
    'single.cpu': 'CPU (JS), ms',
    'single.speed': 'Speedup per output',
    'single.err': 'Error vs reference',
    'single.needData': 'Add a series first.',
    'single.windowTooBig': 'Window must be smaller than the series.',
    'single.computing': 'computing…',
    'single.truncated': 'first {n} points only: the matrix profile is quadratic',
    'single.stages': 'stages: upload {up} ms · compute {disp} ms · readback {rb} ms',
    'single.refCapped': 'reference on the first {n} of {total} outputs',
    'single.chunks': 'chunks: {n} (series exceeds the buffer cap)',
    'single.shareDone': 'result copied — paste it anywhere',
    'chart.hint': 'wheel = zoom · drag = pan · double-click = reset · bar = scrub · coloured ticks = jump',
    'chart.empty': 'run a function — the result plot appears here',
    'single.error': 'error: {msg}',
    'single.noGpu': 'WebGPU unavailable: {msg}',

    'task.dot': 'sliding dot product',
    'task.mass': 'distance profile',
    'task.stats': 'rolling mean',
    'task.nn': 'nearest neighbour',
    'task.stump': 'matrix profile',
    'task.nnDetail': 'nearest neighbour · index {idx} · distance {dist}',

    'batch.title': '3. Batch: many series × many windows',
    'batch.lead': 'The point of the library: compute a pile of tasks in one pass, keeping data on the device, instead of upload-compute-download on every call.',
    'batch.count': 'Series',
    'batch.len': 'Length',
    'batch.windows': 'Windows',
    'batch.run': 'Run batch',
    'batch.runOne': 'Same, one by one (for comparison)',
    'batch.tasks': 'Tasks',
    'batch.batchMs': 'Batch, ms',
    'batch.oneMs': 'One by one, ms',
    'batch.gain': 'Batch gain',
    'batch.computing': 'computing {tasks} tasks…',
    'batch.oneComputing': 'computing {tasks} calls one by one…',
    'batch.detail': 'batch stages: upload {up} ms · compute {disp} ms · readback {rb} ms · {rate} tasks/s',
    'batch.needBatch': 'Now run the batch to compare.',
    'batch.explain': 'The batch keeps data resident: one upload and one readback for the whole pile.',
    'batch.badWindows': 'give at least one window',
    'batch.noGpu': 'WebGPU unavailable',

    'checks.title': 'Checks on this device',
    'checks.lead': 'The same checks the kernel goes through: float64 reference, constant stretches, matrix profile with indices, double-float. Press the button and see that your GPU computes correctly.',
    'checks.run': 'Run the checks',
    'checks.running': 'computing on this device…',
    'checks.passed': 'Checks: {n} of {total} · {ms} ms',
    'checks.failed': 'Checks: {n} of {total} failed',
    'checks.name': 'Check',
    'checks.detail': 'Result',
    'checks.gpu': 'GPU f32, ms',
    'checks.cpu': 'CPU (JS), ms',
    'checks.time': 'Time',
    'checks.note': 'The CPU column is not STUMPY: the library is Python plus numba and does not run in a browser. It is an equivalent implementation on the same device, there to show the order of magnitude. Real STUMPY numbers on this hardware are in the "Measured" table below. The WASM row is the portable CPU tier: on this operation it is not faster than JS, and that is expected.',
    'checks.precision': 'Precision: float32 vs double-float',
    'checks.precisionLead': "This is exactly the case where six of STUMPY's tests fail: values around 1e5, tolerance 1.5e-07. float32 cannot meet it by definition — one ulp at 1e5 is 0.0078.",

    'gallery.title': '4. Results by device',
    'gallery.lead': 'Measurements live only in your browser. Copy one result line to share it — or export the whole gallery as a file.',
    'gallery.copy': 'Copy the last result',
    'gallery.export': 'Export gallery',
    'gallery.import': 'Import gallery',
    'gallery.clear': 'Clear',
    'gallery.empty': 'Empty so far: compute something and rows will appear here.',
    'gallery.when': 'When',
    'gallery.device': 'Device',
    'gallery.env': 'Environment',
    'gallery.task': 'Task',
    'gallery.gpu': 'GPU, ms',
    'gallery.cpu': 'CPU, ms',
    'gallery.speed': '×',
    'gallery.err': 'Error',
    'gallery.needRun': 'compute something first',
    'gallery.importFail': 'import failed: {msg}',

    'about.title': 'What this library is',
    'about.p1': 'NumFast is a compute core assembled like a construction kit. Every capability is an extension: a manifest, an entry point with <code>setup(kernel)</code>, and the implementation in <code>_lib/</code>. Drop a folder in — new functions appear in the kernel, with no rebuild and no restart.',
    'about.p2': 'The same WGSL code runs in Python (wgpu-py → Vulkan/DX12/Metal), in Node and in the browser (WebGPU), and in the WASM build for environments without a GPU. Stack, device and OS are chosen on the spot; the mathematics stays the same.',
    'about.why': 'Why it is fast',
    'about.p3': 'On non-CUDA backends the bottleneck is not kernel quality but the number of launches: dispatch overhead there is 3-5x higher than in CUDA. Whoever fuses passes and keeps data on the device wins. Here the sliding product is a tiled kernel: a workgroup of 256 threads produces 256 outputs, and a slice of the series is loaded into shared memory once and reused by every thread.',
    'about.measured': 'Measured, not promised',
    'about.th1': 'Task',
    'about.th2': 'NumFast (RTX 2060, Vulkan)',
    'about.th3': 'stumpy.mass, CPU',
    'about.th4': 'Speedup',
    'about.accuracy': 'Accuracy: 1e-6 relative to the float64 reference on continuous data, up to 5e-4 on near-constant stretches. We compute in float32; that is enough for a distance profile, and not enough for bit-exact float64 parity.',
    'about.limits': 'Limits, stated honestly',
    'about.l1': 'O(n·m) arithmetic: at m around 20,000 the FFT path wins by roughly 2x.',
    'about.l2': 'Transfer both ways (~4 ms per 4 MB) eats the gain on short tasks.',
    'about.l3': 'The browser caps a single buffer (usually 128-256 MB); long series are processed in chunks overlapping by one window.',
    'about.l4': 'A distance profile is not the whole matrix profile: the quadratic nearest-neighbour search is the next step.',
    'about.memory': 'About memory',
    'about.p4': 'The per-buffer limit is not "how much memory exists" but the browser rule for one allocation. NumFast allocates in small blocks and processes long series in chunks, so a series of any size is handled end to end: the limit becomes a number of passes, not a refusal.',

    'footer.left': 'NumFast · AGPL-3.0 · core and extensions',
    'footer.right': 'WebGPU',

    'err.read': 'could not read {name}: {msg}',
  },
};

const LANG_KEY = 'numfast_demo_lang';
let lang = 'ru';

export function detectLang() {
  const saved = localStorage.getItem(LANG_KEY);
  if (saved === 'ru' || saved === 'en') return saved;
  const nav = (navigator.language || 'en').toLowerCase();
  return nav.startsWith('ru') ? 'ru' : 'en';
}

export function t(key, params = {}) {
  const table = DICT[lang] || DICT.en;
  let s = table[key] ?? DICT.en[key] ?? key;
  for (const [k, v] of Object.entries(params)) s = s.replaceAll(`{${k}}`, String(v));
  return s;
}

export function getLang() {
  return lang;
}

export function setLang(next, { persist = true } = {}) {
  lang = next === 'ru' ? 'ru' : 'en';
  if (persist) localStorage.setItem(LANG_KEY, lang);
  document.documentElement.lang = lang;
  document.title = t('doc.title');
  apply();
  window.dispatchEvent(new CustomEvent('nf-lang', { detail: lang }));
}

// Fills every element carrying a data-i18n key.
export function apply(root = document) {
  for (const el of root.querySelectorAll('[data-i18n]')) {
    const key = el.dataset.i18n;
    const value = t(key);
    if (el.dataset.i18nHtml === '1') el.innerHTML = value;
    else el.textContent = value;
  }
  for (const el of root.querySelectorAll('[data-i18n-aria]')) {
    el.setAttribute('aria-label', t(el.dataset.i18nAria));
  }
}

export function initI18n() {
  lang = detectLang();
  setLang(lang, { persist: false });
  return lang;
}
