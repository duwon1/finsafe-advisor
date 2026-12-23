# CLAUDE.md

이 저장소에서 일하는 Claude Code의 지침이다. 전역 지침과 다르면 이 파일을 따른다.

## 1. 코딩 원칙

출처: [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) (MIT). 안드레 카파시가 짚은 AI 코딩의 흔한 실수를 정리한 네 원칙을 우리말로 옮겨 다듬었다. 빠르기보다 조심하는 쪽이다. 사소한 일에는 판단해서 가볍게 쓴다.

### 생각하고 나서 쓴다

- 가정은 말로 꺼낸다. 확실하지 않으면 묻는다.
- 요청이 여러 뜻으로 읽히면 뜻들을 보여 주고 고르게 한다.
- 더 단순한 길이 있으면 먼저 말한다. 틀렸다고 생각하면 까닭을 들어 반대한다.
- 헷갈리면 멈추고, 무엇이 헷갈리는지 짚어서 묻는다.

### 단순하게 만든다

- 부탁받은 문제를 푸는 가장 적은 코드만 쓴다.
- 한 번 쓸 코드는 그 자리에 바로 쓴다. 설정과 추상화는 부탁받았을 때 만든다.
- 오류 처리는 실제로 일어날 수 있는 일에만 넣는다.
- 200줄을 썼는데 50줄로 되면 다시 쓴다. "경력 많은 개발자가 보면 복잡하다고 할까?"를 스스로 묻는다.

### 필요한 곳만 고친다

- 바뀐 줄마다 어떤 요청 때문인지 댈 수 있어야 한다.
- 옆에 있는 코드, 주석, 모양은 그대로 두고 원래 쓰던 방식에 맞춘다.
- 내가 고쳐서 쓸모없어진 것만 치운다. 전부터 있던 안 쓰는 코드는 지우지 말고 알려 준다.

### 목표를 정하고, 확인될 때까지 돈다

- 시작하기 전에 일을 확인할 수 있는 목표로 바꾼다. "버그를 고쳐" → "버그를 재현하는 테스트를 쓰고 통과시킨다"
- 여러 단계면 `1. 할 일 → 확인: 방법` 꼴로 짧게 적고 시작한다.
- 확인이 통과할 때까지 스스로 고치고 다시 확인한다.

## 2. 그릴 미: 만들기 전에 캐묻기

`grilling` 스킬을 **자주** 쓴다. `/grill-me`는 작성자만 부를 수 있는 이름이므로 Claude는 Skill 도구로 `grilling`을 부른다.

**부르는 때**

- 새 기능, 화면, 실험, 문서를 시작할 때
- 목표나 방향이 바뀌었을 때
- 오래 걸리거나 되돌리기 어려운 일(학습, 최종 평가, 제출)을 시작하기 전
- 작성자가 "어떻게 생각해?", "이게 맞나?"처럼 방향을 물을 때

**묻는 방법**

- 한 번에 하나씩, 추천하는 답을 붙여 "ㅇㅇ"로 답할 수 있게 묻는다. 이 저장소에서는 스킬의 "한 번에 여러 개 묻기" 대신 이 방법을 쓴다.
- 코드, 문서, 검색으로 알 수 있는 것은 직접 찾는다. 작성자에게는 작성자만 정할 수 있는 것을 묻는다.
- 정할 것이 남지 않으면 정한 것을 짧게 정리해 확인받고, 그 내용으로 `superpowers:brainstorming`의 설계를 쓴다. 이미 답한 것은 다시 묻지 않는다.
- 작성자가 "진행해", "바로 해"라고 하면 묻기를 끝내고 남은 것은 추천안으로 정해 한 줄로 알린다.

## 3. 슈퍼파워: 거의 모든 일에 쓰기

일을 시작하기 전에 아래에서 맞는 줄을 찾아 Skill 도구로 부른다. 애매하면 부른다. 한 번에 답할 수 있는 질문과 한두 줄 고치기만 그냥 한다.

| 때 | 스킬 |
| --- | --- |
| 오류, 테스트 실패, 이상한 결과 | `superpowers:systematic-debugging` |
| 무엇을 만들지 정했고 설계를 쓸 때 | `superpowers:brainstorming` |
| 설계가 승인됐고 여러 단계일 때 | `superpowers:writing-plans` |
| 계획이 승인됐을 때 | `superpowers:executing-plans` (에이전트를 쓰라고 하면 `superpowers:subagent-driven-development`) |
| 서로 상관없는 일이 둘 이상일 때 | `superpowers:dispatching-parallel-agents` |
| 기능이나 버그 수정 코드를 쓸 때 | `superpowers:test-driven-development` |
| 기능이나 중요한 문서를 끝냈을 때 | `superpowers:requesting-code-review` → `superpowers:receiving-code-review` |
| 끝났다고 말하기 전, 커밋하기 전 | `superpowers:verification-before-completion` |
| 브랜치의 일이 모두 끝났을 때 | `superpowers:finishing-a-development-branch` |

보통의 순서: `grilling` → `brainstorming` → `writing-plans` → `executing-plans`(안에서 `test-driven-development`) → `requesting-code-review` → `verification-before-completion`
