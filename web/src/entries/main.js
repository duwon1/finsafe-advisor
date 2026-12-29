// 메인 화면의 움직임: 화면 가운데에 온 장면에 맞춰 시계의 밝기를 바꾸고, 글이 시계와 겹치면 시계를 더 어둡게 한다.
export function start(root, ready) {
  root.querySelector('#signout')?.addEventListener('click', async e => {
    e.target.disabled = true;
    await fetch('/api/logout', { method: 'POST' }).catch(() => {});   // 안 됐으면 다시 연 화면에 로그아웃이 그대로 보인다
    location.reload();
  });
  if (new URLSearchParams(location.search).has('demo')) for (const a of root.querySelectorAll('a[href="/login"]')) a.href += '?demo';   // 발표용 주소를 챗봇까지 가져간다
  const over = new AbortController();
  ready.then(clock => over.signal.aborted || follow(root, clock, over.signal));
  return () => over.abort();
}

function follow(root, clock, signal) {
  const box = document.getElementById('stage'), scenes = [...root.querySelectorAll('.scene')];
  const watch = new IntersectionObserver(() => {
    const now = scenes.findLast(s => s.getBoundingClientRect().top <= innerHeight / 2) ?? scenes[0];
    now.classList.add('in');
    clock.fly(now.dataset.pose, now.dataset.pose === 'out' ? 1.8 : 2.6);
  }, { rootMargin: '-50% 0px -50% 0px' });
  scenes.forEach(s => watch.observe(s));

  // 넘기는 동안 글이 밝은 시계 위를 지나가면 시계를 어둡게 하고, 제자리에 오면 다시 밝힌다. 긴 글이 화면을 덮으면 시계를 끈다(컴퓨터에서는 글의 까만 바탕이 시계를 다 가린 다음. 22%는 main.css의 .how)
  const small = matchMedia('(max-aspect-ratio:1/1)'), words = [...root.querySelectorAll('.scene .up > :not(.acts)')], long = root.querySelector('.scene.how'), bar = root.querySelector('.top');
  function giveWay() {
    const h = innerHeight, phone = small.matches, top = long.getBoundingClientRect().top;
    box.classList.toggle('pass', words.some(w => { const r = w.getBoundingClientRect(); return r.top < h * (phone ? .42 : .30) && r.bottom > 0; }));
    bar.classList.toggle('over', top < 60);
    clock.hold(phone ? top < h * .55 : top + long.offsetHeight * .22 < 0);
  }
  addEventListener('scroll', giveWay, { passive: true, signal });
  addEventListener('resize', giveWay, { signal });
  giveWay();
  signal.addEventListener('abort', () => { watch.disconnect(); clock.hold(false); });
}
