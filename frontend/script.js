// 前端交互：上传预览 → 调用 /predict → 渲染结果。结果全部来自后端实时推理。
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const predictBtn = document.getElementById('predictBtn');
const resetBtn = document.getElementById('resetBtn');
const previewBox = document.getElementById('previewBox');
const previewImg = document.getElementById('previewImg');
const fileMeta = document.getElementById('fileMeta');
const msg = document.getElementById('msg');
const resultEmpty = document.getElementById('resultEmpty');
const resultBox = document.getElementById('resultBox');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');

let selectedFile = null;

function setMsg(text, type = '') {
  msg.textContent = text;
  msg.className = 'msg' + (type ? ' ' + type : '');
}

async function checkHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    if (d.status === 'ok' && d.model_loaded) {
      statusDot.className = 'dot on';
      statusText.textContent = '模型已加载，服务正常';
    } else {
      throw new Error();
    }
  } catch (e) {
    statusDot.className = 'dot off';
    statusText.textContent = '模型或服务异常，请检查后端日志';
  }
}

function handleFile(file) {
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    setMsg('文件超过 10 MB，请重新选择', 'error');
    return;
  }
  selectedFile = file;
  previewImg.src = URL.createObjectURL(file);
  previewBox.hidden = false;
  fileMeta.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  predictBtn.disabled = false;
  resetBtn.disabled = false;
  resultEmpty.hidden = true;
  resultBox.hidden = true;
  setMsg('');
}

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => handleFile(e.target.files[0]));
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag');
  handleFile(e.dataTransfer.files[0]);
});

resetBtn.addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  previewBox.hidden = true;
  resultBox.hidden = true;
  resultEmpty.hidden = false;
  predictBtn.disabled = true;
  resetBtn.disabled = true;
  setMsg('');
});

predictBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  const fd = new FormData();
  fd.append('file', selectedFile);
  predictBtn.disabled = true;
  setMsg('正在推理，请稍候…', 'loading');
  try {
    const r = await fetch('/predict', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || '请求失败');
    document.getElementById('predName').textContent = d.category;
    document.getElementById('predClass').textContent = d.prediction;
    document.getElementById('confidence').textContent = (d.confidence * 100).toFixed(1) + '%';
    document.getElementById('elapsed').textContent = d.elapsed_ms + ' ms';
    document.getElementById('modelName').textContent = d.model || 'ResNet18';
    const list = document.getElementById('top3List');
    list.innerHTML = '';
    d.top3.forEach(item => {
      const row = document.createElement('div');
      row.className = 'bar-row';
      row.innerHTML = `<div class="bar-label"><span>${item.name} (${item.class})</span>
        <span>${(item.score * 100).toFixed(1)}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${item.score * 100}%"></div></div>`;
      list.appendChild(row);
    });
    resultEmpty.hidden = true;
    resultBox.hidden = false;
    setMsg('识别完成');
  } catch (e) {
    setMsg('识别失败：' + e.message, 'error');
  } finally {
    predictBtn.disabled = false;
  }
});

checkHealth();
