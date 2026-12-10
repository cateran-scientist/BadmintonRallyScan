(async () => {
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const V = document.getElementById('v');
  const $ = id => document.getElementById(id);
  // 等页面把视频挂上
  for (let i = 0; i < 120; i++) {
    if (typeof D !== 'undefined' && D.path && V.readyState >= 1) break;
    await wait(100);
  }
  if (!(typeof D !== 'undefined' && D.path)) return JSON.stringify({ error: 'page not ready' });
  V.pause();
  await wait(300);

  const press = (key, code) => document.dispatchEvent(
    new KeyboardEvent('keydown', { key, code, bubbles: true }));

  const out = { buttons: [...document.querySelectorAll('.speedpop button')].map(b => b.dataset.rate), trials: [] };
  for (const r of ['0.1', '0.25', '1', '2']) {
    document.querySelector('.speedpop button[data-rate="' + r + '"]').click();
    await wait(200);
    V.currentTime = 100;
    await wait(500);
    const t0 = V.currentTime;
    press('ArrowRight', 'ArrowRight'); await wait(160);
    const t1 = V.currentTime;
    press('ArrowLeft', 'ArrowLeft'); await wait(160);
    const t2 = V.currentTime;
    out.trials.push({
      clicked: r, playbackRate: V.playbackRate, label: $('speedLabel').textContent,
      D_rate: D.rate, smooth: !!(window.slow && slow.on),
      step: +(t1 - t0).toFixed(3), back: +(t2 - t1).toFixed(3),
      on: [...document.querySelectorAll('.speedpop button.on')].map(b => b.dataset.rate)
    });
  }
  // 连按两次 - 从 0.1 应进 1fps
  document.querySelector('.speedpop button[data-rate="0.1"]').click();
  await wait(200);
  press('-', 'Minus'); await wait(150);
  out.from01ToFps = { fpsMode: D.fpsMode, label: $('speedLabel').textContent };
  press('+', 'Equal'); await wait(150);
  out.backToRate = { fpsMode: D.fpsMode, playbackRate: V.playbackRate, label: $('speedLabel').textContent };
  return JSON.stringify(out);
})()
