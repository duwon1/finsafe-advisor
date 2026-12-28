// 구글 로그인 화면에서 숨겨 둔 줄을 필요할 때 보인다. build.mjs가 이 글을 그대로 HTML에 넣는다
const inApp = /KAKAOTALK|NAVER\(inapp|Instagram|FBAV|FB_IAB|Line\//i.test(navigator.userAgent);   // 구글이 앱 안의 브라우저를 막는다(disallowed_useragent)
document.getElementById('inapp').hidden = !inApp;
document.getElementById('problem').hidden = !new URLSearchParams(location.search).has('again');
