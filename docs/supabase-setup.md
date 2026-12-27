# 구글 로그인 켜기

| 버전 | 날짜 | 상태 | 바뀐 점 |
| --- | --- | --- | --- |
| v1.1 | 2026-12-27 | 사용 중 | 1장과 이메일 끄기를 실제로 하고 화면과 다른 곳을 고침. 구글 등록과 `.env`가 남음 |
| v1.0 | 2026-12-27 | 사용 중 | 첫 판. 공식 문서를 보고 적었고, 아직 진짜 계정으로 따라 해 보지 않았다 |

비밀번호와 열쇠 입력은 작성자가 직접 한다. 나머지는 허락을 받고 Claude가 할 수 있다. 모두 무료이고 카드를 등록하지 않는다. 화면의 메뉴 이름은 조금 다를 수 있다.

## 1. Supabase 프로젝트 (2026-12-27에 끝냄)

1. [supabase.com](https://supabase.com)에 GitHub 계정으로 가입하고 New project를 누른다. 요금제는 Free. Region은 처음 값이 Auto라서, 목록을 끝까지 내려 **Northeast Asia (Seoul)** 을 고른다. 만든 뒤에는 바꿀 수 없으니 누르기 전에 다시 본다. "Grant API access to new tables automatically"는 끈다. 필요한 권한은 아래 SQL이 따로 준다.
2. 왼쪽 SQL Editor에 [`supabase/schema.sql`](../supabase/schema.sql)을 통째로 붙여 넣고 Run을 누른다. 지우는 명령(`drop policy`)이 있다는 경고가 나오면 계속한다. 같은 이름의 규칙을 새로 쓰려는 것이다.
3. Authentication → URL Configuration에서 Site URL을 `http://localhost:7860`으로 바꾸고(처음 값은 `localhost:3000`), Redirect URLs에 `http://localhost:7860/auth/callback`을 더한다. 목록에 없는 주소로는 돌아오지 못하고 Site URL로 간다.
4. Authentication → Audit Logs의 "Write audit logs to the database"가 꺼져 있는지 본다(처음부터 꺼져 있었다). 켜 두면 탈퇴한 회원의 기록이 데이터베이스에 남는다.

## 2. 구글

1. [Google Cloud 콘솔](https://console.cloud.google.com)에서 프로젝트를 만들고 Google Auth Platform을 연다. 앱 이름과 이메일을 적고, 대상(Audience)은 External로 한다.
2. Clients → Create client → Web application. Authorized redirect URIs에 `https://프로젝트이름.supabase.co/auth/v1/callback`을 넣는다. 정확한 주소는 아래 3번 화면에 나온다.
3. 나온 Client ID와 Client secret을 Supabase의 Authentication → Sign In / Providers → Google에 넣고 켠다. **비밀 값은 여기에만 넣는다.** 우리 코드와 `.env`에는 넣지 않는다.
4. 같은 화면에서 Email을 끈다(2026-12-27에 끔). 소셜 로그인만 쓰기로 했는데, 켜 두면 누구나 이메일로 가입할 수 있다.

## 3. 우리 서버

1. 저장소의 `.env.example`을 `.env`로 복사하고 Supabase의 Project Settings → API Keys에 있는 주소와 `sb_publishable_`로 시작하는 열쇠를 적는다.
2. `python -m app.web`으로 켜고 `http://localhost:7860`을 연다.

## 4. 확인할 것

- [ ] 구글로 들어와 투자성향을 고르고 상담 화면까지 간다
- [ ] Supabase의 Table Editor에서 `profiles`와 `talks`에 줄이 하나씩 보인다
- [ ] 다른 구글 계정으로 들어가면 앞의 상담이 보이지 않는다
- [ ] 탈퇴하면 두 표와 Authentication → Users에서 모두 사라진다
- [ ] 1시간이 지난 뒤에도 로그아웃되지 않는다

로그인이 안 되면 서버를 켠 창에 `로그인 오류:`로 시작하는 줄이 나온다. 거기에 까닭이 적혀 있다.

인터넷에 올릴 때는 Site URL과 `SITE_URL`을 새 주소로 바꾸고, Redirect URLs에 새 주소의 `/auth/callback`을 더한다.
