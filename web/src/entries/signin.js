// 구글 로그인 화면에서 숨겨 둔 줄을 필요할 때 보인다.
const inApp = /KAKAOTALK|NAVER\(inapp|Instagram|FBAV|FB_IAB|Line\//i.test(navigator.userAgent);   // 구글이 앱 안의 브라우저를 막는다(disallowed_useragent)
export function start(root) {
  root.querySelector('#inapp').hidden = !inApp;
  root.querySelector('#problem').hidden = !new URLSearchParams(location.search).has('again');
}
