const $ = selector => document.querySelector(selector);
const dateFormat = new Intl.DateTimeFormat('zh-CN', {month:'2-digit', day:'2-digit', hour:'2-digit', minute:'2-digit', second:'2-digit', hour12:false});
const countFormat = new Intl.NumberFormat('zh-CN');
const when = value => value ? dateFormat.format(new Date(value)) : '导入记录';

export function fileSize(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.ceil(bytes / 1024)} KB`;
}

export function versionTime(identifier) {
  const match = String(identifier || '').match(/(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/);
  return match ? when(`${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6]}Z`) : '历史实验';
}

export function setupWorkspace({api, toast, refresh, onSelecting}) {
  let snapshot = null;
  let selecting = false;
  let training = false;

  function fillSelect(kind, rows, selected) {
    const select = $(`#${kind}-version`);
    const idKey = kind === 'clean' ? 'task_id' : 'experiment_id';
    const options = rows.map(item => {
      const groups = kind === 'experiment' && (item.clusters.kmeans === item.clusters.agglomerative ? `${item.clusters.kmeans} 群` : `K-Means ${item.clusters.kmeans} 群 / 层次 ${item.clusters.agglomerative} 群`);
      const detail = kind === 'clean' ? `${countFormat.format(item.ratings)} 条评分` : `${item.components} 维 · ${groups}`;
      const option = new Option(`${when(item.created_at)} · ${detail}${item.available ? '' : '（文件缺失）'}`, item[idKey]);
      option.disabled = !item.available;
      return option;
    });
    if (!selected || !rows.some(item => item[idKey] === selected)) {
      const empty = new Option(rows.length ? '请选择版本' : kind === 'clean' ? '尚无清洗结果' : '尚无训练结果', '');
      empty.disabled = true;
      options.unshift(empty);
    }
    select.replaceChildren(...options);
    select.value = rows.some(item => item[idKey] === selected) ? selected : '';
    select.disabled = selecting || !rows.some(item => item.available);
  }

  function render(data) {
    snapshot = data;
    fillSelect('clean', data.versions.clean, data.selection.clean_task_id);
    fillSelect('experiment', data.versions.experiment, data.selection.experiment_id);
    const source = data.versions.clean.find(item => item.task_id === data.experiment?.source_task_id);
    $('#experiment-source').textContent = source ? `训练来源：${when(source.created_at)} 的清洗结果。` : '完成训练后，在这里选择用于预测、分群和降维的实验。';
    $('#clean-help').textContent = data.quality?.available ? '用于质量查询、清洗报告下载和下一次训练。' : '先在对话中执行默认规则清洗。';
    $('#train').disabled = training || selecting || !data.quality?.available;
    const notices = [...data.version_errors];
    if (!data.deepseek_configured) notices.push('请配置 DeepSeek API 后再开始分析。');
    if (!data.model_ready) notices.push(data.quality ? '选择已有分析实验，或使用清洗数据训练新实验。' : '请先执行数据清洗，再训练模型。');
    $('#setup-notice').textContent = notices.join(' ');
    $('#setup-notice').hidden = !notices.length;
    const details = $('#data-status');
    details.replaceChildren();
    const entries = [
      ['清洗版本', data.quality?.data_version], ['实验版本', data.experiment?.experiment_id],
      ['实验训练数据', data.experiment?.data_version],
      ['训练截止 T1', data.quality?.boundaries?.T1], ['验证截止 T2', data.quality?.boundaries?.T2],
      ['训练 / 验证 / 测试', data.quality?.split_counts && Object.values(data.quality.split_counts).map(value => countFormat.format(value)).join(' / ')],
    ];
    for (const [label, value] of entries) {
      if (!value) continue;
      const dt = document.createElement('dt'); dt.textContent = label;
      const dd = document.createElement('dd'); dd.textContent = value;
      details.append(dt, dd);
    }
    for (const [selector, reports] of [['#report-list', true], ['#artifact-list', false]]) {
      const container = $(selector); container.replaceChildren();
      for (const file of data.artifacts.filter(file => file.filename.endsWith('.json') === reports)) {
        const link = document.createElement('a'); link.className = 'artifact-link'; link.href = file.url; link.download = '';
        const label = document.createElement('span'); label.className = 'file-label'; label.textContent = file.label;
        const size = document.createElement('span'); size.className = 'size';
        size.textContent = fileSize(file.size);
        link.append(label, size); container.append(link);
      }
      if (!container.children.length) {
        const empty = document.createElement('p'); empty.className = 'side-copy'; empty.textContent = '完成清洗或训练后可下载。'; container.append(empty);
      }
    }
  }

  for (const kind of ['clean', 'experiment']) {
    $(`#${kind}-version`).addEventListener('change', async event => {
      const id = event.target.value;
      if (!id || selecting) return;
      selecting = true; onSelecting(true);
      $('#clean-version').disabled = true;
      $('#experiment-version').disabled = true;
      $('#train').disabled = true;
      $('#version-status').textContent = '正在切换…';
      try {
        await api('/api/selection', {method:'POST', body:JSON.stringify({kind, id})});
        $('#version-status').textContent = kind === 'clean' ? '已切换清洗数据，当前分析实验保持不变。' : '已切换分析实验，后续问题使用此实验。';
      } catch (error) { $('#version-status').textContent = error.message; }
      finally {
        selecting = false; onSelecting(false);
        try { await refresh(); } catch (error) { render(snapshot); toast(error.message); }
      }
    });
  }

  $('#train').addEventListener('click', async () => {
    if (training || selecting || !snapshot.quality?.available) return;
    const cleanTaskId = snapshot.selection.clean_task_id;
    training = true; render(snapshot);
    $('#train-status').textContent = `正在使用 ${when(snapshot.quality.created_at)} 的清洗结果训练…`;
    try {
      const result = await api('/api/train', {method:'POST', body:JSON.stringify({clean_task_id:cleanTaskId})});
      let job;
      do {
        await new Promise(resolve => setTimeout(resolve, 1600));
        job = await api(`/api/jobs/${result.job_id}`);
        if (job.state === 'running') $('#train-status').textContent = job.stage || '正在训练六种分析模型…';
      } while (job.state === 'running');
      if (job.state === 'failed') {
        $('#train-status').textContent = job.error || '训练未完成。';
        if (job.log_url) {
          const link = document.createElement('a'); link.href = job.log_url; link.download = ''; link.textContent = '下载训练日志';
          $('#train-status').append(document.createElement('br'), link);
        }
      } else $('#train-status').textContent = '训练完成，可在“分析实验”中选择新结果。';
    } catch (error) { $('#train-status').textContent = error.message; }
    finally {
      training = false;
      try { await refresh(); } catch (error) { render(snapshot); toast(error.message); }
    }
  });
  return {render};
}
