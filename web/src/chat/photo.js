// 상담 화면의 시계는 두 번 그리고 멈춘다: 밝은 모습과, 빛을 낮춘 모습. 멈추면 그림 두 장으로 바꾸고 그래픽 카드를 놓아준다. 답을 만드는 모델이 같은 그래픽 카드를 쓴다.
// AI가 자기 말을 버리는 동안(.dark) 막힌 그림이, 설명서의 말이 놓이면(.lit) 빛이 드는 그림이 보인다
function photograph(scene) {
  const photo = document.createElement('canvas'), c = photo.getContext('2d', { willReadFrequently: true });
  const w = photo.width = scene.width, h = photo.height = scene.height;
  c.drawImage(scene, 0, 0);
  const pixels = c.getImageData(0, 0, w, h), p = pixels.data;
  for (let i = 0; i < p.length; i += 4) {   // 까만 곳은 비워서 방의 색이 비치게 한다
    const a = Math.max(p[i], p[i + 1], p[i + 2]);
    if (a) { const m = 255 / a; p[i] *= m; p[i + 1] *= m; p[i + 2] *= m; }
    p[i + 3] = a;
  }
  c.putImageData(pixels, 0, 0);
  return photo;
}

/** box에 시계를 건다. 돌려주는 stop은 지금까지 그린 것으로 멈추게 한다. */
export async function hang(box) {
  let clock, open;
  box.addEventListener('rest', () => {
    const scene = box.querySelector('canvas:not(.photo)'), photo = photograph(scene);
    photo.className = open ? 'photo shut' : 'photo open';
    if (!open) { open = photo; scene.style.visibility = 'hidden'; box.append(photo); clock.fly('shut'); setTimeout(clock.stop, 1800); return; }
    scene.getContext('webgl2').getExtension('WEBGL_lose_context')?.loseContext(); scene.remove(); box.append(photo);
  });
  const { stage } = await import('../clock/stage.js');
  await new Promise(done => requestAnimationFrame(() => setTimeout(done)));   // 대화를 화면에 칠한 다음에 시작한다. 시계를 준비하는 동안은 느린 휴대폰에서 몇 초씩 아무것도 그려지지 않는다
  clock = stage(box, 'chat', true, Math.min(1, Math.sqrt(1.3e6 / (innerWidth * innerHeight))));
  setTimeout(clock.stop, 3000);
  return clock;
}
