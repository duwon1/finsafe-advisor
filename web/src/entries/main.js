// 메인 화면의 움직임: 화면 가운데에 온 장면에 맞춰 시계를 보는 자리를 옮기고, 글이 시계와 겹치면 시계가 비켜 준다.
import { stage } from '../clock/stage.js';

if (new URLSearchParams(location.search).has('demo')) for (const a of document.querySelectorAll('a[href="/login"]')) a.href += '?demo';   // 발표용 주소를 챗봇까지 가져간다
requestAnimationFrame(() => setTimeout(begin));   // 글을 화면에 칠한 다음에 시계를 시작한다. 준비하는 동안은 느린 휴대폰에서 아무것도 그려지지 않는다

function begin() {
  const box = document.getElementById('stage'), clock = stage(box, 'hero'), scenes = [...document.querySelectorAll('.scene')];
  const watch = new IntersectionObserver(() => {
    const now = scenes.findLast(s => s.getBoundingClientRect().top <= innerHeight / 2) ?? scenes[0];
    now.classList.add('in');
    clock.fly(now.dataset.pose, now.dataset.pose === 'out' ? 1.8 : 2.6);
  }, { rootMargin: '-50% 0px -50% 0px' });
  scenes.forEach(s => watch.observe(s));
  matchMedia('(prefers-reduced-motion:reduce)').addEventListener('change', () => location.reload());   // 켜 둔 채 '움직임 줄이기'를 바꾸면 새로 연다

  // 넘기는 동안 글이 밝은 시계 위를 지나가면 시계를 어둡게 하고, 제자리에 오면 다시 밝힌다. 휴대폰에서 긴 글이 화면을 덮으면 시계를 끈다
  const small = matchMedia('(max-aspect-ratio:1/1)'), words = [...document.querySelectorAll('.scene .up > :not(.acts)')], long = document.querySelector('.scene.how'), bar = document.querySelector('.top');
  function giveWay() {
    const h = innerHeight, phone = small.matches, top = long.getBoundingClientRect().top;
    box.classList.toggle('pass', words.some(w => { const r = w.getBoundingClientRect(); return r.top < h * (phone ? .42 : .30) && r.bottom > 0; }));
    bar.classList.toggle('over', top < 60);
    clock.hold(phone && top < h * .55);
  }
  addEventListener('scroll', giveWay, { passive: true });
  addEventListener('resize', giveWay);
  giveWay();
}
