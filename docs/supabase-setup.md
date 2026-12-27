# 구글 로그인 켜기

| 버전 | 날짜 | 상태 | 바뀐 점 |
| --- | --- | --- | --- |
| v1.5 | 2026-12-28 | 사용 중 | 구글에 등록한 앱 이름을 한글 "핀세이프"로 바꿈 |
| v1.4 | 2026-12-28 | 사용 중 | 등록하지 않은 다른 구글 계정으로도 로그인되는 것을 확인함 |
| v1.3 | 2026-12-27 | 사용 중 | 구글의 비밀번호가 필요 없는 방식으로 바꾸고, 모두 끝낸 것을 적음 |
| v1.2 | 2026-12-27 | 사용 중 | 구글의 앱 정보를 등록하고, 게시 상태와 구글 화면에 보이는 이름을 더함 |
| v1.1 | 2026-12-27 | 사용 중 | 1장과 이메일 끄기를 실제로 하고 화면과 다른 곳을 고침. 구글 등록과 `.env`가 남음 |
| v1.0 | 2026-12-27 | 사용 중 | 첫 판. 공식 문서를 보고 적었고, 아직 진짜 계정으로 따라 해 보지 않았다 |

2026-12-27에 모두 끝냈다. 다시 만들 때 이 순서를 따른다. 비밀번호를 넣는 곳은 없다. 모두 무료이고 카드를 등록하지 않는다. 화면의 메뉴 이름은 조금 다를 수 있다.

## 1. Supabase 프로젝트 (2026-12-27에 끝냄)

1. [supabase.com](https://supabase.com)에 GitHub 계정으로 가입하고 New project를 누른다. 요금제는 Free. Region은 처음 값이 Auto라서, 목록을 끝까지 내려 **Northeast Asia (Seoul)** 을 고른다. 만든 뒤에는 바꿀 수 없으니 누르기 전에 다시 본다. "Grant API access to new tables automatically"는 끈다. 필요한 권한은 아래 SQL이 따로 준다.
2. 왼쪽 SQL Editor에 [`supabase/schema.sql`](../supabase/schema.sql)을 통째로 붙여 넣고 Run을 누른다. 지우는 명령(`drop policy`)이 있다는 경고가 나오면 계속한다. 같은 이름의 규칙을 새로 쓰려는 것이다.
3. Authentication → URL Configuration은 지금 방식에서 쓰지 않는다. 처음 방식 때 넣은 `localhost:7860`이 남아 있고 그대로 두어도 된다.
4. Authentication → Audit Logs의 "Write audit logs to the database"가 꺼져 있는지 본다(처음부터 꺼져 있었다). 켜 두면 탈퇴한 회원의 기록이 데이터베이스에 남는다.

## 2. 구글 (2026-12-27에 끝냄)

1. [Google Cloud 콘솔](https://console.cloud.google.com)에서 프로젝트를 만들고 Google Auth Platform을 연다. 앱 이름과 이메일을 적고, 대상(Audience)은 External로 한다(프로젝트 `finsafe`). 이메일은 로그인하는 사람에게도 보인다.
   - 게시 상태가 "테스트 중"이어도 이름, 이메일, 프로필만 받으면 누구나 로그인할 수 있다([구글 도움말](https://support.google.com/cloud/answer/15549945)의 예외). 콘솔 화면에는 테스트 사용자만 된다고 적혀 있지만, 등록하지 않은 계정으로도 경고 없이 로그인됐다(2026-12-28).
   - 앱 이름은 한글 "핀세이프"로 등록했고, 구글 화면에 그대로 나오는 것을 확인했다. 카카오와 네이버를 붙일 때도 같은 이름으로 등록한다. 로고까지 나오려면 브랜드 인증을 받아야 한다.
2. Clients → Create client → Web application. Authorized redirect URIs에 `http://localhost:7860/auth/callback`을 넣는다. 만들 때 나오는 비밀번호(Client secret)는 쓰지 않으므로 적어 두지 않는다.
3. 나온 Client ID만 Supabase의 Authentication → Sign In / Providers → Google의 Client IDs에 넣고 켠다. Client Secret은 비워 두고, "Skip nonce checks"는 켜지 않는다.
4. 같은 화면에서 Email을 끈다(2026-12-27에 끔). 소셜 로그인만 쓰기로 했는데, 켜 두면 누구나 이메일로 가입할 수 있다.

## 3. 우리 서버

1. 저장소의 `.env.example`을 `.env`로 복사하고 Supabase의 Project Settings → API Keys에 있는 주소와 `sb_publishable_`로 시작하는 열쇠, 구글의 Client ID를 적는다. 세 값이 모두 있어야 켜진다.
2. `python -m app.web`으로 켜고 `http://localhost:7860`을 연다.

## 4. 확인할 것

- [x] 구글로 들어와 투자성향을 고르고 상담 화면까지 간다
- [x] 서버를 껐다 켜도 하던 상담이 이어지고, 다시 로그인하면 지난 상담이 보인다
- [x] 등록하지 않은 다른 구글 계정으로도 들어와지고, 새 회원으로 시작한다
- [x] 탈퇴하면 두 표와 로그인 기록이 모두 사라진다
- [x] 토큰을 새로 받아도 로그아웃되지 않는다 (요청마다 새로 받게 해서 7번 확인)

로그인이 안 되면 서버를 켠 창에 `로그인 오류:`로 시작하는 줄이 나온다. 거기에 까닭이 적혀 있다.

인터넷에 올릴 때는 구글의 Authorized redirect URIs에 새 주소의 `/auth/callback`을 더하고 `SITE_URL`을 새 주소로 바꾼다. 구글의 Audience에서 앱을 게시하려면 홈페이지와 개인정보 안내의 주소도 적어야 한다.
